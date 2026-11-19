import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import xarray as xr


from scipy.spatial import cKDTree

import config
from load_pooled import (
    ROW_ORDER,
    _sanitize,
    _subset_years,
    apply_mask_exact,
    load_all_pooled_masked_defaults,
)


EARTH_RADIUS_KM = 6371.0

REALIZATION_DIMS = ("member", "sample", "gcm")


def _spatial_dims(da: xr.DataArray) -> List[str]:
    return [d for d in da.dims if d not in ("time", *REALIZATION_DIMS)]

def _find_coord(da: xr.DataArray, kind: str) -> xr.DataArray:
    names = {"lat": {"lat", "latitude", "nav_lat"}, "lon": {"lon", "longitude", "nav_lon"}}[kind]
    std = "latitude" if kind == "lat" else "longitude"
    for name, coord in da.coords.items():
        if name.lower() in names or str(coord.attrs.get("standard_name", "")).lower() == std:
            return coord
    raise ValueError(f"No {kind} coordinate found")




def _spatial_points(da: xr.DataArray) -> np.ndarray:
    sdims = _spatial_dims(da)
    lat = _find_coord(da, "lat")
    lon = _find_coord(da, "lon")
    if lat.ndim == 1 and lon.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon.values, lat.values)
        lat2d = xr.DataArray(lat2d, dims=sdims)
        lon2d = xr.DataArray(lon2d, dims=sdims)
    else:
        lat2d, lon2d = xr.broadcast(lat, lon)
        lat2d = lat2d.transpose(*sdims)
        lon2d = lon2d.transpose(*sdims)
    return np.column_stack((lat2d.values.ravel(), lon2d.values.ravel()))


def _latlon_to_unit_xyz(points: np.ndarray) -> np.ndarray:
    lat = np.radians(points[:, 0]); lon = np.radians(points[:, 1])
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))



def _chord_to_km(chord: np.ndarray) -> np.ndarray:
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def build_pairs_by_bin(obs: xr.DataArray, bin_edges: np.ndarray, mask: Optional[xr.DataArray] = None) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    points = _spatial_points(obs)
    if mask is None:
        valid_idx = np.arange(points.shape[0], dtype=int)
    else:
        sdims = _spatial_dims(obs)
        m = mask.isel(time=0, drop=True) if "time" in mask.dims else mask
        mflat = m.transpose(*sdims).values.ravel()
        valid_idx = np.flatnonzero(np.isfinite(mflat) & (mflat > 0))
    xyz = _latlon_to_unit_xyz(points[valid_idx])
    tree = cKDTree(xyz)
    max_chord = 2.0 * np.sin(float(bin_edges[-1]) / (2.0 * EARTH_RADIUS_KM))
    pairs = tree.query_pairs(max_chord, output_type="ndarray")

    if pairs.size == 0:
        raise ValueError(f"No pairs found within max lag {float(bin_edges[-1])} km")

    chord = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    distances = _chord_to_km(chord)
    bin_number = np.digitize(distances, bin_edges) - 1
    nb = len(bin_edges) - 1
    i_by_bin, j_by_bin = [], []
    for b in range(nb):
        sel = pairs[bin_number == b]
        if sel.size == 0:
            i_by_bin.append(np.array([], dtype=int)); j_by_bin.append(np.array([], dtype=int))
        else:
            i_by_bin.append(sel[:, 0]); j_by_bin.append(sel[:, 1])
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return i_by_bin, j_by_bin, centers, valid_idx



def _standardize_timewise(values: np.ndarray) -> np.ndarray:

    mean = np.nanmean(values, axis=1, keepdims=True)  # (R,1,K)
    std = np.nanstd(values, axis=1, ddof=1, keepdims=True)  # (R,1,K)
    std[std == 0] = np.nan
    return (values - mean) / std


def _grid_stats_from_ensemble_mean(mod_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    ens_ts = np.nanmean(mod_values, axis=0)  # (time, K)
    mean = np.nanmean(ens_ts, axis=0)  # (K,)
    std = np.nanstd(ens_ts, axis=0, ddof=1)  # (K,)
    std[std == 0] = np.nan
    return mean[None, None, :], std[None, None, :]


def semivariogram_rmse(
    obs: xr.DataArray,
    mod: xr.DataArray,
    bin_edges: np.ndarray,
    mask: Optional[xr.DataArray] = None,
    standardize: bool = True,
    realization_batch: int = 3,
) -> Dict[str, Any]:


    i_by_bin, j_by_bin, centers, valid_idx = build_pairs_by_bin(obs, bin_edges, mask)
    spatial_dims = [d for d in obs.dims if d not in ("time", *REALIZATION_DIMS)]

    obs_values = _to_numpy_3d(obs, spatial_dims, valid_idx)
    mod_values = _to_numpy_3d(mod, spatial_dims, valid_idx)

    if standardize:
        obs_mean = np.nanmean(obs_values, axis=1, keepdims=True)
        obs_std = np.nanstd(obs_values, axis=1, ddof=1, keepdims=True)
        obs_std[obs_std == 0] = np.nan
        obs_values_z = (obs_values - obs_mean) / obs_std
    else:
        obs_values_z = obs_values.copy()

    if standardize:
        mod_mean, mod_std = _grid_stats_from_ensemble_mean(mod_values)
        mod_values_z = (mod_values - mod_mean) / mod_std
    else:
        mod_values_z = mod_values.copy()

    obs_arr = obs_values_z[0]  # (time, K)
    times = obs_arr.shape[0]
    nb = len(i_by_bin)
    obs_gamma = np.full((times, nb), np.nan)
    for b, (i_idx, j_idx) in enumerate(zip(i_by_bin, j_by_bin)):
        if i_idx.size == 0:
            continue
        dif = obs_arr[:, i_idx] - obs_arr[:, j_idx]  # (time, n_pairs)
        obs_gamma[:, b] = 0.5 * np.nanmean(dif * dif, axis=1)

    realizations = int(mod_values_z.shape[0])
    sqsum = np.zeros(nb, dtype=float)
    count = np.zeros(nb, dtype=int)

    for start in range(0, realizations, realization_batch):
        stop = min(start + realization_batch, realizations)
        mod_batch = mod_values_z[start:stop]  # (batch, time, K)
        batch = mod_batch.shape[0]
        mod_gamma_batch = np.full((batch, times, nb), np.nan)
        for b, (i_idx, j_idx) in enumerate(zip(i_by_bin, j_by_bin)):
            if i_idx.size == 0:
                continue
            dif = mod_batch[:, :, i_idx] - mod_batch[:, :, j_idx]  # (batch, time, n_pairs)
            mod_gamma_batch[:, :, b] = 0.5 * np.nanmean(dif * dif, axis=2)
        diffs = mod_gamma_batch - obs_gamma[None, :, :]  # (batch, time, nb)
        finite = np.isfinite(diffs)
        count += finite.sum(axis=(0, 1))
        sqsum += np.where(finite, diffs * diffs, 0.0).sum(axis=(0, 1))

    rmse = np.sqrt(np.divide(sqsum, count, out=np.full(nb, np.nan), where=count > 0))

    return {"lag_km": centers, "rmse": rmse, "obs_gamma": obs_gamma}


def _load_obs(args: argparse.Namespace, loaded: Any) -> Dict[str, xr.DataArray]:
    root = Path(config.BASE_DIR) / "sasthana/Downscaling/Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold"
    tas_file = Path(args.obs_tas_file) if args.obs_tas_file else root / "TabsD_step1_latlon.nc"
    pr_file = Path(args.obs_pr_file) if args.obs_pr_file else root / "RhiresD_step1_latlon.nc"
    with xr.open_dataset(tas_file) as ds:
        obs_tas = _sanitize(ds[args.obs_tas_var], "tas").load()
    with xr.open_dataset(pr_file) as ds:
        obs_pr = _sanitize(ds[args.obs_pr_var], "pr").load()
    obs_tas = apply_mask_exact(_subset_years(obs_tas, args.eval_start, args.eval_end), loaded.hr_mask)
    obs_pr = apply_mask_exact(_subset_years(obs_pr, args.eval_start, args.eval_end), loaded.hr_mask)
    return {"tas": obs_tas, "pr": obs_pr}


def _match_baseline_key(data: Dict[str, Any], label: str) -> Optional[str]:
    def normalize(value: str) -> str:
        return "".join(c.lower() for c in value if c.isalnum())
    target = normalize(label)
    return next((k for k in data if normalize(k) == target), None)



def _to_numpy_3d(da: xr.DataArray, spatial_dims: List[str], valid_idx: np.ndarray) -> np.ndarray:
    # accept inputs that already have a 'realization' dim (created by align_realizations)
    if "realization" in da.dims:
        da_s = da
    else:
        realization_dims = [d for d in REALIZATION_DIMS if d in da.dims]
        if realization_dims:
            da_s = da.stack(realization=realization_dims)
        else:
            da_s = da.expand_dims(realization=[0])
    if "time" not in da_s.dims:
        da_s = da_s.expand_dims(time=[0])
    da_s = da_s.transpose("realization", "time", *spatial_dims)
    vals = np.asarray(da_s.values).reshape(da_s.sizes["realization"], da_s.sizes["time"], -1)
    return vals[..., valid_idx]

def align_realizations(da: xr.DataArray, target: int, method: str = "repeat") -> xr.DataArray:

    realization_dims = [d for d in REALIZATION_DIMS if d in da.dims]
    if realization_dims:
        da_s = da.stack(realization=realization_dims)
    else:
        da_s = da.expand_dims(realization=[0])
    n = int(da_s.sizes["realization"])
    if n == target:
        return da_s
    if n > target:
        if method == "first":
            return da_s.isel(realization=slice(0, target))
        idx = np.sort(np.random.choice(n, size=target, replace=False))
        return da_s.isel(realization=idx)
    # n < target
    idx = np.tile(np.arange(n), int(np.ceil(target / n)))[:target]
    return da_s.isel(realization=idx)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default=None)
    parser.add_argument("--eval_start", type=int, default=2015)
    parser.add_argument("--eval_end", type=int, default=2023)
    parser.add_argument("--max_lag", type=float, default=12.0)
    parser.add_argument("--bin_width", type=float, default=1.0)
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--realization_batch", type=int, default=3)
    parser.add_argument("--out_dir", default="MSE_Analysis_Simplified/BCSR_Stats_DDIM/Correlogram_bcsr_csv/per_label_semivariogram")
    parser.add_argument("--obs_tas_file", default=None)
    parser.add_argument("--obs_pr_file", default=None)
    parser.add_argument("--obs_tas_var", default="TabsD")
    parser.add_argument("--obs_pr_var", default="RhiresD")
    args = parser.parse_args()

    labels = [l.strip() for l in args.labels.split(",")] if args.labels else ROW_ORDER
    loaded = load_all_pooled_masked_defaults(eval_start=args.eval_start, eval_end=args.eval_end)
    observations = _load_obs(args, loaded)
    bin_edges = np.arange(1.0, args.max_lag + args.bin_width, args.bin_width)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for label in labels:
        found_key = _match_baseline_key(loaded.data["tas"], label) or _match_baseline_key(loaded.data["pr"], label)
        if found_key is None:
            print(f"[skip] {label}")
            continue
        for variable in ("tas", "pr"):
            mod_da = loaded.data[variable][found_key]

            target_E = 3 if "DDIM" not in found_key else 30
            mod_da = align_realizations(mod_da, target=target_E, method="repeat")
            print(f"[info] Aligning {found_key} realizations to target {target_E}")

            res = semivariogram_rmse(
                observations[variable],
                mod_da,
                bin_edges,
                mask=loaded.hr_mask,
                standardize=args.standardize,
                realization_batch=args.realization_batch,
            )

            safe_label = found_key.replace(" ", "_")
            np.savetxt(
                out / f"semivariogram_rmse_{safe_label}_{variable}.csv",
                np.column_stack((res["lag_km"], res["rmse"])),
                fmt="%.5f",
                delimiter=",",
                header="lag_km,rmse",
                comments="",
            )

            print(f"[ok] {found_key} | {variable}")


if __name__ == "__main__":
    main()