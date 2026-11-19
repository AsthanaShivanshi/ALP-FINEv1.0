from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm
import pandas as pd

import config
from load_means import ROW_ORDER, load_all_means_masked

SEASONS = ["DJF", "MAM", "JJA", "SON"]
SEASON_MONTHS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
TABLE_ROWS = ROW_ORDER
PLOT_EXTENT = [5.8, 10.6, 45.7, 47.9]


def _select_season(da: xr.DataArray, season: str) -> xr.DataArray:
    months = SEASON_MONTHS[season]
    return da.sel(time=da.time.dt.month.isin(months))


def _spearman_map(tas: xr.DataArray, pr: xr.DataArray) -> xr.DataArray:
    tas_vals = tas.values
    pr_vals = pr.values

    tas_ranked = np.argsort(np.argsort(tas_vals, axis=0), axis=0).astype(float)
    pr_ranked = np.argsort(np.argsort(pr_vals, axis=0), axis=0).astype(float)

    mask = np.isfinite(tas_vals) & np.isfinite(pr_vals)
    tas_ranked[~mask] = np.nan
    pr_ranked[~mask] = np.nan

    tas_mean = np.nanmean(tas_ranked, axis=0, keepdims=True)
    pr_mean = np.nanmean(pr_ranked, axis=0, keepdims=True)

    cov = np.nanmean((tas_ranked - tas_mean) * (pr_ranked - pr_mean), axis=0)
    std_tas = np.nanstd(tas_ranked, axis=0)
    std_pr = np.nanstd(pr_ranked, axis=0)

    rho = cov / (std_tas * std_pr + 1e-12)
    rho = np.where((std_tas <= 1e-12) | (std_pr <= 1e-12), np.nan, rho)

    result = xr.DataArray(
        rho,
        coords={k: v for k, v in tas.coords.items() if k != "time"},
        dims=[d for d in tas.dims if d != "time"],
    )
    return result


def _get_latlon(ds: xr.Dataset, da: xr.DataArray):
    if "lat" in da.coords and "lon" in da.coords:
        return da["lat"].values, da["lon"].values
    if "latitude" in da.coords and "longitude" in da.coords:
        return da["latitude"].values, da["longitude"].values

    for lon_name, lat_name in [("lon", "lat"), ("longitude", "latitude")]:
        if lon_name in ds and lat_name in ds:
            return ds[lat_name].values, ds[lon_name].values

    ydim, xdim = da.dims[-2], da.dims[-1]
    return np.arange(da.sizes[ydim]), np.arange(da.sizes[xdim])


def _seasonal_spatial_mean_spearman(tas: xr.DataArray, pr: xr.DataArray, season: str) -> float:
    tas_s = _select_season(tas, season)
    pr_s = _select_season(pr, season)
    rho_map = _spearman_map(tas_s, pr_s)
    return float(np.nanmean(rho_map.values))


def _add_season_mean(summary: dict[str, dict[str, float]]) -> None:
    for stats in summary.values():
        clean = [stats[s] for s in SEASONS if np.isfinite(stats.get(s, np.nan))]
        if clean:
            stats["Mean_4_seasons"] = float(np.mean(clean))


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
        for season in SEASONS:
            row[season] = stats.get(season, np.nan)
        row["Mean_4_seasons"] = stats.get("Mean_4_seasons", np.nan)
        rows.append(row)

    index_order = list(TABLE_ROWS)
    if obs_row:
        row = {"model": "OBS"}
        for season in SEASONS:
            row[season] = obs_row.get(season, np.nan)
        row["Mean_4_seasons"] = obs_row.get("Mean_4_seasons", np.nan)
        rows.append(row)
        index_order += ["OBS"]

    df = pd.DataFrame(rows).set_index("model").reindex(index_order)
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_file = tables_dir / out_name
    df.to_csv(out_file)
    print(f"[ok] {out_file}")


def plot_spearman_maps(model_data: dict, obs_tas: xr.DataArray, obs_pr: xr.DataArray, out_dir: Path, eval_start: int, eval_end: int) -> None:
    obs_maps = {}
    for season in SEASONS:
        obs_tas_s = _select_season(obs_tas, season)
        obs_pr_s = _select_season(obs_pr, season)
        if obs_tas_s.sizes["time"] > 0:
            obs_maps[season] = _spearman_map(obs_tas_s, obs_pr_s)

    vmin, vmax = -0.5, 0.5
    cmap = plt.cm.RdBu_r
    norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)

    summary_abs: dict[str, dict[str, float]] = {}
    summary_diff: dict[str, dict[str, float]] = {}
    obs_summary: dict[str, float] = {}

    for season in SEASONS:
        fig = plt.figure(figsize=(16, 18))
        gs = fig.add_gridspec(5, 2, right=0.92, wspace=0.1, hspace=0.3)

        obs_map = obs_maps.get(season)
        if obs_map is not None:
            obs_summary[season] = float(np.nanmean(obs_map.values))
        mesh_list = []

        for idx, model_name in enumerate(TABLE_ROWS):
            row, col = idx // 2, idx % 2
            ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())

            model_tas = model_data.get(model_name, {}).get("tas")
            model_pr = model_data.get(model_name, {}).get("pr")

            if model_tas is None or model_pr is None or obs_map is None:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(model_name, fontsize=13, fontweight="bold", loc="left")
                ax.axis("off")
                continue

            tas_s = _select_season(model_tas, season)
            pr_s = _select_season(model_pr, season)

            if tas_s.sizes["time"] == 0:
                ax.text(0.5, 0.5, "No season", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(model_name, fontsize=13, fontweight="bold", loc="left")
                ax.axis("off")
                continue

            rho_map = _spearman_map(tas_s, pr_s)
            diff = rho_map - obs_map

            ds = tas_s.to_dataset(name="tas")
            lat, lon = _get_latlon(ds, diff)

            mesh = ax.pcolormesh(lon, lat, diff.values, cmap=cmap, norm=norm,
                                 transform=ccrs.PlateCarree(), rasterized=True)
            mesh_list.append(mesh)

            ax.coastlines(resolution="10m", linewidth=0.5)
            ax.add_feature(cfeature.BORDERS, linewidth=0.3)
            ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
            ax.set_title(model_name, fontsize=13, fontweight="bold", loc="left")
            ax.axis("off")

            # Absolute spatial-mean rho, and spatial mean of the plotted diff field
            summary_abs.setdefault(model_name, {})[season] = float(np.nanmean(rho_map.values))
            summary_diff.setdefault(model_name, {})[season] = float(np.nanmean(diff.values))

        cax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(mesh_list[0], cax=cax, norm=norm, cmap=cmap, label="Δ Spearman ρ")
        cbar.ax.tick_params(labelsize=11)

        out_file = out_dir / f"spearman_diff_{season}_{eval_start}_{eval_end}.png"
        plt.savefig(out_file, dpi=300, bbox_inches="tight")
        print(f"[ok] {out_file}")
        plt.close(fig)

    # 4-season averages
    _add_season_mean(summary_abs)
    _add_season_mean(summary_diff)
    _add_season_mean({"OBS": obs_summary})

    tables_dir = Path("MSE_Analysis_Simplified/BCSR_Stats_DDIM/Tables")
    _save_summary_table(summary_abs, tables_dir, "spearman_spatial_summary.csv", obs_row=obs_summary)
    _save_summary_table(summary_diff, tables_dir, "spearman_spatial_summary_diff.csv")


def main() -> None:
    base = Path(config.BASE_DIR) / "sasthana/Downscaling"
    ds_root = base / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold"

    ap = argparse.ArgumentParser()
    ap.add_argument("--ens_root", default=str(base / "GCM_pipeline_simplified/ALP-FINEv1.0/Ensmeans_DDIM"))
    ap.add_argument("--obs_tas_file", default=str(ds_root / "TabsD_step1_latlon.nc"))
    ap.add_argument("--obs_pr_file", default=str(ds_root / "RhiresD_step1_latlon.nc"))
    ap.add_argument("--obs_tas_var", default="TabsD")
    ap.add_argument("--obs_pr_var", default="RhiresD")
    ap.add_argument("--mask_hr_file", default=str(ds_root / "Swiss_Mask_HR.nc"))
    ap.add_argument("--eval_start", type=int, default=2015)
    ap.add_argument("--eval_end", type=int, default=2023)
    ap.add_argument("--plot_dir", default="MSE_Analysis_Simplified/BCSR_Stats_DDIM/Figures")
    args = ap.parse_args()

    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_all_means_masked(
        ens_root=args.ens_root,
        mask_hr_file=args.mask_hr_file,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        variables=["tas", "pr"],
    )

    with xr.open_dataset(args.obs_tas_file) as ds:
        obs_tas = ds[args.obs_tas_var].sel(time=slice(f"{args.eval_start}-01-01", f"{args.eval_end}-12-31"))
    with xr.open_dataset(args.obs_pr_file) as ds:
        obs_pr = ds[args.obs_pr_var].sel(time=slice(f"{args.eval_start}-01-01", f"{args.eval_end}-12-31"))

    model_data = {}
    for name in TABLE_ROWS:
        tas = loaded.data.get("tas", {}).get(name)
        pr = loaded.data.get("pr", {}).get(name)
        if tas is not None and pr is not None:
            model_data[name] = {"tas": tas, "pr": pr}

    plot_spearman_maps(model_data, obs_tas, obs_pr, plot_dir, args.eval_start, args.eval_end)


if __name__ == "__main__":
    main()