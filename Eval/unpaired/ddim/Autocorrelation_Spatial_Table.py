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
from load_means import ROW_ORDER, GCM_CHAINS, _sanitize, _subset_years, apply_mask_exact, load_all_means_masked

VARS = ["tas", "pr"]
TABLE_ROWS = ROW_ORDER
PLOT_EXTENT = [5.8, 10.6, 45.7, 47.9]


def _deseasonalize(da: xr.DataArray) -> xr.DataArray:
    """Subtract the daily climatological mean (day-of-year) from the time series."""
    if "time" not in da.coords or da.sizes.get("time", 0) == 0:
        return da
    clim = da.groupby("time.dayofyear").mean("time")
    return (da.groupby("time.dayofyear") - clim).drop_vars("dayofyear", errors="ignore")


def _lag1_autocorr_map(da: xr.DataArray) -> xr.DataArray:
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
    per_gcm: dict[str, dict[str, dict[str, float]]] | None = None,
) -> None:
    rows = []
    for model_name in TABLE_ROWS:
        stats = summary.get(model_name, {})
        if not stats:
            continue
        row = {"model": model_name}
        for key in stats:
            row[key] = stats[key]
        if per_gcm and model_name in per_gcm:
            for gcm, val in per_gcm[model_name].items():
                for metric_key, metric_val in val.items():
                    row[f"{metric_key}_{gcm}"] = metric_val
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
    abs_means_raw: dict[str, float] = {}
    diff_means_raw: dict[str, float] = {}
    per_gcm_means: dict[str, dict[str, dict[str, float]]] = {}

    for idx, model_name in enumerate(TABLE_ROWS):
        row, col = idx // 2, idx % 2
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())

        da_dict = model_data.get(model_name)
        if not da_dict:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(model_name, fontsize=13, fontweight="bold", loc="left")
            ax.axis("off")
            continue

        per_model_acf_ds, per_model_acf_raw = [], []
        per_gcm_means.setdefault(model_name, {})
        for gcm in GCM_CHAINS:
            da = da_dict.get(gcm)
            if da is None:
                continue
            acf_gcm_ds = _lag1_autocorr_map(_deseasonalize(da))
            acf_gcm_raw = _lag1_autocorr_map(da)
            per_model_acf_ds.append(acf_gcm_ds)
            per_model_acf_raw.append(acf_gcm_raw)
            per_gcm_means[model_name][gcm] = {
                f"{var}_lag1_mean": float(np.nanmean(acf_gcm_ds.values)),
                f"{var}_lag1_mean_raw": float(np.nanmean(acf_gcm_raw.values)),
            }

        if not per_model_acf_ds:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(model_name, fontsize=13, fontweight="bold", loc="left")
            ax.axis("off")
            continue

        acf_map = xr.concat(per_model_acf_ds, dim="gcm").mean("gcm")
        acf_map_raw = xr.concat(per_model_acf_raw, dim="gcm").mean("gcm")
        diff = acf_map - obs_acf

        abs_means[model_name] = float(np.nanmean(acf_map.values))
        diff_means[model_name] = float(np.nanmean(diff.values))
        abs_means_raw[model_name] = float(np.nanmean(acf_map_raw.values))
        diff_means_raw[model_name] = float(np.nanmean((acf_map_raw - obs_acf).values))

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

    return abs_means, diff_means, abs_means_raw, diff_means_raw, per_gcm_means


def main() -> None:
    base = Path(config.BASE_DIR)
    ds_root = base / "data/preprocessed"

    ap = argparse.ArgumentParser()
    ap.add_argument("--ens_root", default=str(base / "RCM_pipeline/Ensmeans_DDIM"))
    ap.add_argument("--obs_tas_file", default=str(ds_root / "TabsD_step1_latlon.nc"))
    ap.add_argument("--obs_pr_file", default=str(ds_root / "RhiresD_step1_latlon.nc"))
    ap.add_argument("--obs_tas_var", default="TabsD")
    ap.add_argument("--obs_pr_var", default="RhiresD")
    ap.add_argument("--mask_hr_file", default=str(ds_root / "Swiss_Mask_HR.nc"))
    ap.add_argument("--mask_hr_var", default="TabsD")
    ap.add_argument("--eval_start", type=int, default=2015)
    ap.add_argument("--eval_end", type=int, default=2023)
    ap.add_argument("--plot_dir", default="Figures")
    args = ap.parse_args()

    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_all_means_masked(
        ensmeans_ddim_root=args.ens_root,
        mask_hr_file=args.mask_hr_file,
        mask_hr_var=args.mask_hr_var,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        variables=VARS,
    )

    summary_abs: dict[str, dict[str, float]] = {}
    summary_diff: dict[str, dict[str, float]] = {}
    obs_abs: dict[str, float] = {}
    per_gcm_all: dict[str, dict[str, dict[str, float]]] = {}

    for var in VARS:
        obs = _load_obs(args, var, loaded.hr_mask)
        obs_acf = _lag1_autocorr_map(_deseasonalize(obs))
        obs_abs[f"{var}_lag1_mean"] = float(np.nanmean(obs_acf.values))
        obs_abs[f"{var}_lag1_mean_raw"] = float(np.nanmean(_lag1_autocorr_map(obs).values))

        model_data = {}
        for baseline in TABLE_ROWS:
            da_dict = loaded.data.get(var, {}).get(baseline, {})
            if da_dict:
                model_data[baseline] = da_dict

        abs_means, diff_means, abs_raw, diff_raw, per_gcm_var = plot_acf_spatial_maps(
            model_data, obs_acf, var, plot_dir, args.eval_start, args.eval_end
        )

        for model_name, val in abs_means.items():
            summary_abs.setdefault(model_name, {})[f"{var}_lag1_mean"] = val
        for model_name, val in diff_means.items():
            summary_diff.setdefault(model_name, {})[f"{var}_lag1_mean"] = val
        for model_name, val in abs_raw.items():
            summary_abs.setdefault(model_name, {})[f"{var}_lag1_mean_raw"] = val
        for model_name, val in diff_raw.items():
            summary_diff.setdefault(model_name, {})[f"{var}_lag1_mean_raw"] = val
        for baseline, gcm_dict in per_gcm_var.items():
            for gcm, metric_dict in gcm_dict.items():
                per_gcm_all.setdefault(baseline, {}).setdefault(gcm, {}).update(metric_dict)

    tables_dir = Path("Tables")
    _save_summary_table(summary_abs, tables_dir, "autocorr_lag1_summary.csv",
                        obs_row=obs_abs, per_gcm=per_gcm_all)
    _save_summary_table(summary_diff, tables_dir, "autocorr_lag1_summary_diff.csv",
                        per_gcm=per_gcm_all)


if __name__ == "__main__":
    main()