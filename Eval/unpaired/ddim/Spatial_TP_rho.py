"""
Spatial inter-variable taspr spearman.

rho_S(T_t, P_t) is calculated across spatial cells at each time step.

RMSE = sqrt(mean_{e,t}[(rho_obs(t) - rho_mod(e,t))**2])

Temperature and precipitation use the same pooled realization index.
Spatial alignment is positional.
"""


import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import xarray as xr
from scipy.stats import rankdata

import config
from load_pooled import (
    ROW_ORDER,
    _sanitize,
    _subset_years,
    apply_mask_exact,
    load_all_pooled_masked_defaults,
)

REALIZATION_DIMS = ("member", "sample", "gcm")


def _spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:


    valid = np.isfinite(x) & np.isfinite(y)
    count = valid.sum(axis=-1)

    rx = rankdata(
        np.where(valid, x, np.nan),
        axis=-1,
        method="average",
        nan_policy="omit",
    )
    ry = rankdata(
        np.where(valid, y, np.nan),
        axis=-1,
        method="average",
        nan_policy="omit",
    )

    divisor = np.maximum(count[..., None], 1)
    dx = np.where(
        valid,
        rx - np.nansum(rx, axis=-1, keepdims=True) / divisor,
        0.0,
    )
    dy = np.where(
        valid,
        ry - np.nansum(ry, axis=-1, keepdims=True) / divisor,
        0.0,
    )

    numerator = np.sum(dx * dy, axis=-1)
    denominator = np.sqrt(
        np.sum(dx * dx, axis=-1) * np.sum(dy * dy, axis=-1)
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full(count.shape, np.nan, dtype=np.float64),
        where=(count >= 3) & (denominator > 0),
    )


def _valid_mask(
    tas: xr.DataArray,
    pr: xr.DataArray,
    mask: Optional[xr.DataArray],
) -> np.ndarray:


    ref_t = tas.isel(time=0, drop=True) if "time" in tas.dims else tas
    ref_p = pr.isel(time=0, drop=True) if "time" in pr.dims else pr

    valid = (
        np.isfinite(ref_t.values.ravel())
        & np.isfinite(ref_p.values.ravel())
    )

    if mask is not None:
        m = mask.isel(time=0, drop=True) if "time" in mask.dims else mask
        values = m.values.ravel()
        valid &= np.isfinite(values) & (values > 0)

    return np.flatnonzero(valid)


def _stack_realizations(da: xr.DataArray) -> xr.DataArray:


    real_dims = [d for d in REALIZATION_DIMS if d in da.dims]

    if real_dims:
        da = da.stack(realization=real_dims)
    else:
        da = da.expand_dims(realization=[0])

    if "time" not in da.dims:
        da = da.expand_dims(time=[0])

    return da


def _numpy_block(
    da: xr.DataArray,
    valid_idx: np.ndarray,
) -> np.ndarray:

    spatial_dims = [
        d for d in da.dims if d not in ("realization", "time")
    ]

    values = np.asarray(
        da.transpose("realization", "time", *spatial_dims).values
    )
    values = values.reshape(values.shape[0], values.shape[1], -1)

    if valid_idx.size and valid_idx[-1] >= values.shape[-1]:
        raise ValueError(
            "Observation and model spatial grids have different sizes"
        )

    return values[..., valid_idx]


def _rhos_batched(
    tas: xr.DataArray,
    pr: xr.DataArray,
    valid_idx: np.ndarray,
    realizations: int,
    times: int,
    realization_batch: int,
    time_batch: int,
) -> np.ndarray:
    """Calculate spatial TP correlations in bounded-memory batches."""
    result = np.full(
        (realizations, times),
        np.nan,
        dtype=np.float64,
    )

    for e0 in range(0, realizations, realization_batch):
        e1 = min(e0 + realization_batch, realizations)

        for t0 in range(0, times, time_batch):
            t1 = min(t0 + time_batch, times)
            selection = {
                "realization": slice(e0, e1),
                "time": slice(t0, t1),
            }

            tas_values = _numpy_block(tas.isel(selection), valid_idx)
            pr_values = _numpy_block(pr.isel(selection), valid_idx)

            result[e0:e1, t0:t1] = _spearman_rows(
                tas_values,
                pr_values,
            )

    return result


def compute_tp_rho_rmse(
    obs_tas: xr.DataArray,
    obs_pr: xr.DataArray,
    mod_tas: xr.DataArray,
    mod_pr: xr.DataArray,
    mask: Optional[xr.DataArray] = None,
    realization_batch: int = 4,
    time_batch: int = 32,
) -> Dict[str, Any]:


    valid_idx = _valid_mask(obs_tas, obs_pr, mask)
    if valid_idx.size < 3:
        raise ValueError(f"Only {valid_idx.size} valid spatial cells found")

    obs_tas = _stack_realizations(obs_tas)
    obs_pr = _stack_realizations(obs_pr)
    mod_tas = _stack_realizations(mod_tas)
    mod_pr = _stack_realizations(mod_pr)

    times = obs_tas.sizes["time"]
    if obs_pr.sizes["time"] < times:
        raise ValueError("Observation precipitation time series is too short")
    if mod_tas.sizes["time"] < times or mod_pr.sizes["time"] < times:
        raise ValueError("Model time series is shorter than observations")

    realizations = min(
        mod_tas.sizes["realization"],
        mod_pr.sizes["realization"],
    )

    obs_rhos = _rhos_batched(
        obs_tas,
        obs_pr,
        valid_idx,
        realizations=1,
        times=times,
        realization_batch=1,
        time_batch=time_batch,
    )[0]

    mod_rhos = _rhos_batched(
        mod_tas,
        mod_pr,
        valid_idx,
        realizations=realizations,
        times=times,
        realization_batch=realization_batch,
        time_batch=time_batch,
    )

    differences = mod_rhos - obs_rhos[None, :]
    finite = np.isfinite(differences)
    count = finite.sum()

    rmse = (
        float(
            np.sqrt(
                np.sum(
                    np.where(finite, differences * differences, 0.0)
                )
                / count
            )
        )
        if count
        else np.nan
    )

    return {
        "rmse": rmse,
        "obs_rhos": obs_rhos,
        "mod_rhos": mod_rhos,
    }


def _load_obs(
    args: argparse.Namespace,
    loaded: Any,
) -> Dict[str, xr.DataArray]:
    root = (
        Path(config.BASE_DIR)
        / "sasthana/Downscaling/Downscaling_Models/"
        "Dataset_Setup_I_Chronological_12km_No_Threshold"
    )

    tas_file = (
        Path(args.obs_tas_file)
        if args.obs_tas_file
        else root / "TabsD_step1_latlon.nc"
    )
    pr_file = (
        Path(args.obs_pr_file)
        if args.obs_pr_file
        else root / "RhiresD_step1_latlon.nc"
    )

    # Arrays are loaded immediately, so explicit Dask chunking is unnecessary.
    with xr.open_dataset(tas_file) as ds:
        obs_tas = _sanitize(ds[args.obs_tas_var], "tas").load()

    with xr.open_dataset(pr_file) as ds:
        obs_pr = _sanitize(ds[args.obs_pr_var], "pr").load()

    obs_tas = apply_mask_exact(
        _subset_years(obs_tas, args.eval_start, args.eval_end),
        loaded.hr_mask,
    )
    obs_pr = apply_mask_exact(
        _subset_years(obs_pr, args.eval_start, args.eval_end),
        loaded.hr_mask,
    )

    return {"tas": obs_tas, "pr": obs_pr}


def _match_baseline_key(
    data: Dict[str, Any],
    label: str,
) -> Optional[str]:
    def normalize(value: str) -> str:
        return "".join(
            character.lower()
            for character in value
            if character.isalnum()
        )

    target = normalize(label)
    return next(
        (key for key in data if normalize(key) == target),
        None,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels",
        default=None,
        help="Comma-separated labels; default is all ROW_ORDER labels",
    )
    parser.add_argument("--eval_start", type=int, default=2015)
    parser.add_argument("--eval_end", type=int, default=2023)
    parser.add_argument(
        "--out_dir",
        default="MSE_Analysis_Simplified/BCSR_Stats_DDIM/TP_Rho_bcsr_csv/per_label_csv",
    )
    parser.add_argument("--obs_tas_file", default=None)
    parser.add_argument("--obs_pr_file", default=None)
    parser.add_argument("--obs_tas_var", default="TabsD")
    parser.add_argument("--obs_pr_var", default="RhiresD")
    parser.add_argument("--realization_batch", type=int, default=4)
    parser.add_argument("--time_batch", type=int, default=32)
    args = parser.parse_args()

    if args.realization_batch < 1 or args.time_batch < 1:
        parser.error("Batch sizes must be positive")

    labels = (
        [label.strip() for label in args.labels.split(",")]
        if args.labels
        else ROW_ORDER
    )

    loaded = load_all_pooled_masked_defaults(
        eval_start=args.eval_start,
        eval_end=args.eval_end,
    )
    observations = _load_obs(args, loaded)

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for label in labels:
        found_key = (
            _match_baseline_key(loaded.data["tas"], label)
            or _match_baseline_key(loaded.data["pr"], label)
        )

        if not found_key:
            print(f"[skip] {label}")
            continue

        if (
            found_key not in loaded.data["tas"]
            or found_key not in loaded.data["pr"]
        ):
            print(f"[warn] {found_key} missing tas or pr; skipping")
            continue

        result = compute_tp_rho_rmse(
            observations["tas"],
            observations["pr"],
            loaded.data["tas"][found_key],
            loaded.data["pr"][found_key],
            mask=loaded.hr_mask,
            realization_batch=args.realization_batch,
            time_batch=args.time_batch,
        )

        safe_label = found_key.replace(" ", "_")

        with open(
            output_dir / f"tp_rho_rmse_{safe_label}.csv",
            "w",
        ) as file:
            file.write("rmse\n")
            file.write(f"{result['rmse']}\n")

        np.savez_compressed(
            output_dir / f"tp_rho_{safe_label}.npz",
            obs_rhos=result["obs_rhos"],
            mod_rhos=result["mod_rhos"],
        )

        print(f"[ok] {found_key} | RMSE={result['rmse']:.4f}")


if __name__ == "__main__":
    main()