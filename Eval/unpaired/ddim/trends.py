from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

import config
from load_means import load_all_means_masked


TABLE_ROWS = [
    "Swiss coarse",
    "EQM + Bilinear",
    "CDF-t + Bilinear",
    "dOTC + Bilinear",
    "EQM + Bilinear + U-Net",
    "CDF-t + Bilinear + U-Net",
    "dOTC + Bilinear + U-Net",
    "EQM + Bilinear + U-Net + DDIM",
    "CDF-t + Bilinear + U-Net + DDIM",
    "dOTC + Bilinear + U-Net + DDIM",
    "fine-scale EQM",
]

SAMPLE_DIM_CANDIDATES = ("member", "sample")


def _resolve_sample_dim(da: xr.DataArray, sample_dim: str = "auto") -> str | None:
    if sample_dim != "auto":
        if sample_dim not in da.dims:
            raise ValueError(
                f"sample dimension '{sample_dim}' not found in dims={da.dims}"
            )
        return sample_dim

    for dim in SAMPLE_DIM_CANDIDATES:
        if dim in da.dims:
            return dim

    return None


def _subset_period(da: xr.DataArray, y0: int, y1: int) -> xr.DataArray:
    if "time" not in da.dims:
        return da

    if "time" not in da.coords:
        raise ValueError(
            "DataArray contains a 'time' dimension but no 'time' coordinate."
        )

    return da.sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))


def _spatiotemporal_mean(
    da: xr.DataArray,
    sample_dim: str | None,
) -> float:
    """
    Calculate one scalar mean over time, space, and ensemble/sample dimensions.
    """
    dims = list(da.dims)

    if sample_dim is not None and sample_dim in dims:
        dims.remove(sample_dim)

    if dims:
        da = da.mean(dim=dims, skipna=True)

    if sample_dim is not None and sample_dim in da.dims:
        da = da.mean(dim=sample_dim, skipna=True)

    value = float(da.values)
    return value if np.isfinite(value) else np.nan


def _year_coverage(da: xr.DataArray) -> tuple[int | None, int | None]:
    if "time" not in da.coords or da.sizes.get("time", 0) == 0:
        return None, None

    years = da["time"].dt.year.values
    return int(np.min(years)), int(np.max(years))


def trend_change_stats(
    da: xr.DataArray,
    hist_start: int,
    hist_end: int,
    scen_start: int,
    scen_end: int,
    sample_dim: str = "auto",
    min_denom: float = 1e-6,
    change_mode: str = "relative",
    change_col: str = "period_change",
) -> dict[str, float]:
    """
    Calculate historical and scenario spatiotemporal means.

    Relative change is calculated from the two scalar means:

        (scenario_mean - historical_mean) / historical_mean * 100

    It is not calculated grid cell by grid cell.
    """
    sample_dim_resolved = _resolve_sample_dim(da, sample_dim)

    hist = _subset_period(da, hist_start, hist_end)
    scen = _subset_period(da, scen_start, scen_end)

    if "time" in da.dims:
        if hist.sizes.get("time", 0) == 0 or scen.sizes.get("time", 0) == 0:
            return {
                "hist_mean": np.nan,
                "scen_mean": np.nan,
                change_col: np.nan,
            }

    hist_mean = _spatiotemporal_mean(hist, sample_dim_resolved)
    scen_mean = _spatiotemporal_mean(scen, sample_dim_resolved)

    if not np.isfinite(hist_mean) or not np.isfinite(scen_mean):
        change = np.nan
    elif change_mode == "absolute":
        change = scen_mean - hist_mean
    elif change_mode == "relative":
        if abs(hist_mean) <= min_denom:
            change = np.nan
        else:
            change = (scen_mean - hist_mean) / hist_mean * 100.0
    else:
        raise ValueError(f"unsupported change_mode='{change_mode}'")

    return {
        "hist_mean": hist_mean,
        "scen_mean": scen_mean,
        change_col: change,
    }


def _build_parser() -> argparse.ArgumentParser:
    base = Path(config.BASE_DIR) / "sasthana/Downscaling"

    parser = argparse.ArgumentParser(
        description="Compute historical versus scenario spatiotemporal statistics."
    )
    parser.add_argument(
        "--ens_root",
        default=str(base / "GCM_pipeline_simplified/ALP-FINEv1.0/Ensmeans_DDIM"),
    )
    parser.add_argument("--var", choices=["tas", "pr"], default=None)
    parser.add_argument(
        "--vars",
        nargs="+",
        choices=["tas", "pr"],
        default=["tas", "pr"],
    )
    parser.add_argument("--mask_hr_file", required=True)
    parser.add_argument("--mask_hr_var", default="TabsD")
    parser.add_argument("--hist_start", type=int, default=1981)
    parser.add_argument("--hist_end", type=int, default=2010)
    parser.add_argument("--scen_start", type=int, default=2070)
    parser.add_argument("--scen_end", type=int, default=2099)
    parser.add_argument(
        "--sample_dim",
        default="auto",
        choices=["auto", "member", "sample"],
    )
    parser.add_argument("--min_denom", type=float, default=1e-6)
    parser.add_argument("--reference_row", default=None)
    parser.add_argument("--out_csv", default=None)

    return parser


def _resolve_out_csv(
    args: argparse.Namespace,
    var: str,
    n_vars: int,
) -> Path:
    if args.out_csv:
        path = Path(args.out_csv)

        if n_vars == 1:
            return path

        if path.suffix.lower() == ".csv":
            return path.with_name(f"{path.stem}_{var}{path.suffix}")

        return path / (
            f"trend_{var}_{args.hist_start}_{args.hist_end}"
            f"_to_{args.scen_start}_{args.scen_end}.csv"
        )

    return Path(
        f"MSE_Analysis_Simplified/BCSR_Stats_DDIM/Tables/"
        f"trend_{var}_{args.hist_start}_{args.hist_end}"
        f"_to_{args.scen_start}_{args.scen_end}.csv"
    )


def _load_swiss_mme(
    ens_root: Path,
    var: str,
) -> Optional[xr.DataArray]:
    """
    Load the Swiss MME historical and scenario files.

    Only the requested variable is accepted. The function never silently
    substitutes another numeric variable.
    """
    hist = (
        ens_root
        / "Swiss"
        / "historical"
        / "day"
        / var
        / "v20250415"
        / f"MME_mean_Swiss_historical_{var}_all.nc"
    )
    scen = (
        ens_root
        / "Swiss"
        / "ssp370"
        / "day"
        / var
        / "v20250415"
        / f"MME_mean_Swiss_ssp370_{var}_all.nc"
    )

    candidates = [path for path in (hist, scen) if path.exists()]
    if not candidates:
        return None

    try:
        ds = xr.open_mfdataset(
            [str(path) for path in candidates],
            combine="by_coords",
            parallel=False,
        )
    except Exception:
        datasets = []

        for path in candidates:
            try:
                datasets.append(xr.open_dataset(path))
            except Exception:
                continue

        if not datasets:
            return None

        ds = xr.concat(
            datasets,
            dim="time",
            data_vars="minimal",
            coords="minimal",
            join="outer",
        )

    data_vars = list(ds.data_vars)
    if not data_vars:
        ds.close()
        return None

    def is_numeric_var(name: str) -> bool:
        return ds[name].dtype.kind in ("f", "i", "u")

    if var in ds.data_vars and is_numeric_var(var):
        chosen_var = var
    else:
        case_insensitive_matches = [
            name
            for name in data_vars
            if name.lower() == var.lower() and is_numeric_var(name)
        ]

        if not case_insensitive_matches:
            available = ", ".join(data_vars)
            ds.close()
            raise ValueError(
                f"Swiss MME file does not contain numeric variable '{var}'. "
                f"Available variables: {available}"
            )

        chosen_var = case_insensitive_matches[0]

    da = ds[chosen_var]

    if "time" not in da.dims:
        ds.close()
        raise ValueError(
            f"Swiss MME variable '{chosen_var}' has no 'time' dimension."
        )

    if "time" not in da.coords:
        ds.close()
        raise ValueError(
            f"Swiss MME variable '{chosen_var}' has no 'time' coordinate."
        )

    if "bnds" in da.dims:
        da = da.mean(dim="bnds", skipna=True)

    try:
        da = da.sortby("time")
        _, index = np.unique(da["time"].values, return_index=True)
        da = da.isel(time=index)
    except Exception:
        pass

    da = da.load()
    ds.close()

    return da


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.hist_start > args.hist_end:
        raise ValueError("hist_start must be <= hist_end")

    if args.scen_start > args.scen_end:
        raise ValueError("scen_start must be <= scen_end")

    if args.min_denom <= 0:
        raise ValueError("min_denom must be > 0")

    ens_root = Path(args.ens_root).expanduser().resolve()
    mask_file = Path(args.mask_hr_file).expanduser().resolve()

    print(f"[info] cwd={Path.cwd()}")
    print(f"[info] ens_root={ens_root}")
    print(f"[info] mask_hr_file={mask_file}")

    if not ens_root.exists():
        raise FileNotFoundError(f"ens_root does not exist: {ens_root}")

    if not mask_file.exists():
        raise FileNotFoundError(f"mask_hr_file does not exist: {mask_file}")

    vars_to_run = [args.var] if args.var else args.vars
    vars_to_run = list(dict.fromkeys(vars_to_run))

    for var in vars_to_run:
        if var == "tas":
            change_mode = "absolute"
            change_col = "period_change_abs"
            bias_col = "period_bias_vs_reference_abs"
        else:
            change_mode = "relative"
            change_col = "period_change_pct"
            bias_col = "period_bias_vs_reference_pct"

        loaded = load_all_means_masked(
            ens_root=ens_root,
            mask_hr_file=mask_file,
            mask_hr_var=args.mask_hr_var,
            eval_start=min(args.hist_start, args.scen_start),
            eval_end=max(args.hist_end, args.scen_end),
            variables=[var],
        )

        swiss_da = _load_swiss_mme(ens_root, var)

        if swiss_da is not None:
            if not hasattr(loaded, "data"):
                raise RuntimeError(
                    "loaded object from load_all_means_masked "
                    "has no 'data' attribute"
                )

            loaded.data.setdefault(var, {})["Swiss coarse"] = swiss_da

            if hasattr(loaded, "missing") and isinstance(loaded.missing, dict):
                missing = loaded.missing.get(var, [])
                if "Swiss coarse" in missing:
                    missing.remove("Swiss coarse")
                    loaded.missing[var] = missing

        missing = loaded.missing.get(var, [])
        available = list(loaded.data.get(var, {}).keys())

        if missing:
            print(f"[warn] missing baselines for {var}: {missing}")

        print(f"[info] loaded baselines for {var}: {available}")

        if not available:
            raise RuntimeError(
                f"No baselines loaded for var={var}. "
                "Check --ens_root, template paths, and file names."
            )

        table = pd.DataFrame(
            index=TABLE_ROWS,
            columns=["hist_mean", "scen_mean", change_col],
            dtype=float,
        )

        for baseline in TABLE_ROWS:
            da = loaded.data.get(var, {}).get(baseline)

            if da is None:
                print(f"[warn] baseline not loaded: {baseline}")
                continue

            y0, y1 = _year_coverage(da)
            print(
                f"[info] {var} | {baseline}: "
                f"year coverage={y0}..{y1}, dims={da.dims}"
            )

            values = trend_change_stats(
                da=da,
                hist_start=args.hist_start,
                hist_end=args.hist_end,
                scen_start=args.scen_start,
                scen_end=args.scen_end,
                sample_dim=args.sample_dim,
                min_denom=args.min_denom,
                change_mode=change_mode,
                change_col=change_col,
            )

            for key, value in values.items():
                table.loc[baseline, key] = value

        if table[change_col].isna().all():
            raise RuntimeError(
                f"All values in '{change_col}' are NaN for var={var}. "
                "Likely time-window mismatch or failed data loading."
            )

        if args.reference_row and args.reference_row in table.index:
            reference_value = table.loc[args.reference_row, change_col]
            table[bias_col] = table[change_col] - reference_value
        elif args.reference_row:
            print(
                f"[warn] reference_row not found in table index: "
                f"{args.reference_row}"
            )

        out_csv = _resolve_out_csv(args, var, len(vars_to_run))
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_csv, float_format="%.4f")

        print(f"[ok] wrote {out_csv}")

        del loaded, table
        gc.collect()


if __name__ == "__main__":
    main()