from __future__ import annotations

import argparse
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import pearsonr

import config
from load_means import ROW_ORDER, _sanitize, _subset_years, apply_mask_exact, load_all_means_masked

VARS = ["tas", "pr"]
TABLE_ROWS = ROW_ORDER
PLOT_EXTENT = [5.8, 10.6, 45.7, 47.9]


def _lag1_autocorr_map(da: xr.DataArray) -> xr.DataArray:
    """Compute lag-1 Pearson autocorrelation gridwise."""
    vals = da.values
    spatial_shape = vals.shape[1:]
    acf = np.full(spatial_shape, np.nan, dtype=float)

    for i in range(spatial_shape[0]):
        for j in range(spatial_shape[1]):
            ts = vals[:, i, j]
            valid = ~np.isnan(ts)
            if valid.sum() < 3:
                acf[i, j] = np.nan
                continue
            ts = ts[valid]
            try:
                r, _ = pearsonr(ts[:-1], ts[1:])
                acf[i, j] = r
            except Exception:
                acf[i, j] = np.nan

    return xr.DataArray(
        acf,
        coords={k: v for k, v in da.coords.items() if k != "time"},
        dims=[d for d in da.dims if d != "time"],
    )


def _get_latlon(da: xr.DataArray):
    if "lat" in da.coords and "lon" in da.coords:
        return da["lat"].values, da["lon"].values
    if "latitude" in da.coords and "longitude" in da.coords:
        return da["latitude"].values, da["longitude"].values

    for lon_name, lat_name in [("lon", "lat"), ("longitude", "latitude")]:
        if lon_name in da.coords and lat_name in da.coords:
            return da.coords[lat_name].values, da.coords[lon_name].values

    ydim, xdim = da.dims[-2], da.dims[-1]
    return np.arange(da.sizes[ydim]), np.arange(da.sizes[xdim])


def _load_obs(args, var: str, hr_mask: xr.DataArray) -> xr.DataArray:
    if var == "tas":
        with xr.open_dataset(args.obs_tas_file) as ds:
            da = ds[args.obs_tas_var]
    else:
        with xr.open_dataset(args.obs_pr_file) as ds:
            da = ds[args.obs_pr_var]

    da = apply_mask_exact(
        _subset_years(_sanitize(da, var), args.eval_start, args.eval_end),
        hr_mask,
    )
    return da


def _save_summary_table(
    summary: dict[str, dict[str, float]],
    tables_dir: Path,
    out_name: str,
    obs_row: dict[str, float] | None = None,
) -> None:
    rows = []
    for model_name in TABLE_ROWS:
        stats = summary.get(model_name, {})
        if not stats:
            continue
        row = {"model": model_name}
        if "tas_lag1_mean" in stats:
            row["tas_lag1_mean"] = stats["tas_lag1_mean"]
        if "pr_lag1_mean" in stats:
            row["pr_lag1_mean"] = stats["pr_lag1_mean"]
        rows.append(row)

    index_order = list(TABLE_ROWS)
    if obs_row:
        rows.append({"model": "OBS", **obs_row})
        index_order += ["OBS"]

    df = pd.DataFrame(rows).set_index("model").reindex(index_order)
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_file = tables_dir / out_name
    df.to_csv(out_file)
    print(f"[ok] {out_file}")


def plot_acf_spatial_maps(
    model_data: dict,
    obs_acf: xr.DataArray,
    var: str,
    out_dir: Path,
    eval_start: int,
    eval_end: int,
) -> tuple[dict[str, float], dict[str, float]]:
    if var == "tas":
        vmin, vmax = -0.08, 0.08
        cmap = plt.cm.coolwarm
        label = "Δ Lag-1 ACF (tas)"
    else:
        vmin, vmax = -0.04, 0.04
        cmap = plt.cm.PiYG
        label = "Δ Lag-1 ACF (pr)"

    norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(16, 18))
    gs = fig.add_gridspec(5, 2, right=0.92, wspace=0.1, hspace=0.3)
    mesh_list = []
    abs_means: dict[str, float] = {}
    diff_means: dict[str, float] = {}

    for idx, model_name in enumerate(TABLE_ROWS):
        row, col = idx // 2, idx % 2
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())

        model_da = model_data.get(model_name)
        if model_da is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(model_name, fontsize=13, fontweight="bold", loc="left")
            ax.axis("off")
            continue

        acf_map = _lag1_autocorr_map(model_da)
        diff = acf_map - obs_acf


        abs_means[model_name] = float(np.nanmean(acf_map.values))
        diff_means[model_name] = float(np.nanmean(diff.values))

        lat, lon = _get_latlon(acf_map)
        mesh = ax.pcolormesh(
            lon, lat, diff.values,
            cmap=cmap, norm=norm,
            transform=ccrs.PlateCarree(),
            rasterized=True,
        )
        mesh_list.append(mesh)

        ax.coastlines(resolution="10m", linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
        ax.set_title(model_name, fontsize=10, fontweight="bold", loc="left")
        ax.axis("off")

    cax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
    fig.colorbar(mesh_list[0], cax=cax, norm=norm, cmap=cmap, label=label, extend="both")

    out_file = out_dir / f"autocorr_lag1_spatial_diff_{var}_{eval_start}_{eval_end}.pdf"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    print(f"[ok] {out_file}")
    plt.close(fig)

    return abs_means, diff_means


def main() -> None:
    base = Path(config.BASE_DIR) / "sasthana/Downscaling"
    ds_root = base / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold"

    ap = argparse.ArgumentParser()
    ap.add_argument("--ens_root", default=str(base / "GCM_pipeline_simplified/ALP-FINEv1.0/Ensmeans_CFM"))
    ap.add_argument("--obs_tas_file", default=str(ds_root / "TabsD_step1_latlon.nc"))
    ap.add_argument("--obs_pr_file", default=str(ds_root / "RhiresD_step1_latlon.nc"))
    ap.add_argument("--obs_tas_var", default="TabsD")
    ap.add_argument("--obs_pr_var", default="RhiresD")
    ap.add_argument("--mask_hr_file", default=str(ds_root / "Swiss_Mask_HR.nc"))
    ap.add_argument("--mask_hr_var", default="TabsD")
    ap.add_argument("--eval_start", type=int, default=2015)
    ap.add_argument("--eval_end", type=int, default=2023)
    ap.add_argument("--plot_dir", default="MSE_Analysis_Simplified/BCSR_Stats/Figures")
    args = ap.parse_args()

    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_all_means_masked(
        ens_root=args.ens_root,
        mask_hr_file=args.mask_hr_file,
        mask_hr_var=args.mask_hr_var,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        variables=VARS,
    )

    summary_abs: dict[str, dict[str, float]] = {}
    summary_diff: dict[str, dict[str, float]] = {}
    obs_abs: dict[str, float] = {}

    for var in VARS:
        obs = _load_obs(args, var, loaded.hr_mask)
        obs_acf = _lag1_autocorr_map(obs)
        obs_abs[f"{var}_lag1_mean"] = float(np.nanmean(obs_acf.values))

        model_data = {}
        for baseline in TABLE_ROWS:
            da = loaded.data.get(var, {}).get(baseline)
            if da is not None:
                model_data[baseline] = da

        abs_means, diff_means = plot_acf_spatial_maps(
            model_data, obs_acf, var, plot_dir, args.eval_start, args.eval_end
        )

        for model_name, val in abs_means.items():
            summary_abs.setdefault(model_name, {})[f"{var}_lag1_mean"] = val
        for model_name, val in diff_means.items():
            summary_diff.setdefault(model_name, {})[f"{var}_lag1_mean"] = val

    tables_dir = Path("MSE_Analysis_Simplified/BCSR_Stats/Tables")
    _save_summary_table(summary_abs, tables_dir, "autocorr_lag1_summary.csv", obs_row=obs_abs)
    _save_summary_table(summary_diff, tables_dir, "autocorr_lag1_summary_diff.csv")


if __name__ == "__main__":
    main()