import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
from scipy.stats import rankdata

from tqdm.auto import tqdm

import config
from load_pooled_wet import (
    ROW_ORDER,
    _sanitize,
    _subset_years,
    apply_mask_exact,
    load_all_pooled_masked_defaults,
)


from Spatial_Semivariogram import build_pairs_by_bin, _to_numpy_3d, align_realizations, REALIZATION_DIMS


def _rank_fields(values: np.ndarray, time_batch: int = 1000) -> np.ndarray:
    R, T, K = values.shape
    ranks = np.full(values.shape, np.nan, dtype=float)
    for t0 in tqdm(range(0, T, time_batch), desc="Ranking time blocks", leave=False):
        t1 = min(t0 + time_batch, T)
        block = values[:, t0:t1, :].reshape(-1, K)
        ranks_block = rankdata(block, axis=1, method="average", nan_policy="omit")
        ranks[:, t0:t1, :] = ranks_block.reshape(R, t1 - t0, K)
    return ranks


def _rhos_batched(values: np.ndarray, i_by_bin: List[np.ndarray], j_by_bin: List[np.ndarray],
                  time_batch: int = 32) -> np.ndarray:
    R, T, K = values.shape
    nb = len(i_by_bin)
    res = np.full((R, T, nb), np.nan)

    ranks = _rank_fields(values, time_batch=max(time_batch, 256))

    for b in tqdm(range(nb), desc="Computing rhos per bin", leave=False):
        i_idx, j_idx = i_by_bin[b], j_by_bin[b]
        if i_idx.size == 0:
            continue
        xi = ranks[:, :, i_idx]
        xj = ranks[:, :, j_idx]

        valid_pair = np.isfinite(xi) & np.isfinite(xj)
        n_valid = valid_pair.sum(axis=2)

        mean_xi = np.nanmean(xi, axis=2, keepdims=True)
        mean_xj = np.nanmean(xj, axis=2, keepdims=True)

        dx = xi - mean_xi
        dy = xj - mean_xj

        cov = np.nansum(dx * dy, axis=2)
        var_x = np.nansum(dx * dx, axis=2)
        var_y = np.nansum(dy * dy, axis=2)

        den = np.sqrt(var_x * var_y)

        mask = (n_valid >= 3) & (den > 0) & np.isfinite(cov)
        out = np.full(cov.shape, np.nan, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[mask] = cov[mask] / den[mask]
        res[:, :, b] = out

    return res


def _grid_stats_from_ensemble_mean(mod_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ens_ts = np.nanmean(mod_values, axis=0)  # (time, K)
    mean = np.nanmean(ens_ts, axis=0)  # (K,)
    std = np.nanstd(ens_ts, axis=0, ddof=1)  # (K,)
    std[std == 0] = np.nan
    return mean[None, None, :], std[None, None, :]


def lagged_rho(
    obs: xr.DataArray,
    mod: xr.DataArray,
    bin_edges: np.ndarray,
    mask: Optional[xr.DataArray] = None,
    standardize: bool = True,
    realization_batch: int = 3,
    time_batch: int = 32,
) -> Dict[str, Any]:
    i_by_bin, j_by_bin, centers, valid_idx = build_pairs_by_bin(obs, bin_edges, mask)
    spatial_dims = [d for d in obs.dims if d not in ("time", *REALIZATION_DIMS)]

    obs_values = _to_numpy_3d(obs, spatial_dims, valid_idx)   # (1, T, K)
    mod_values = _to_numpy_3d(mod, spatial_dims, valid_idx)   # (R, T, K)

    if standardize:
        obs_mean = np.nanmean(obs_values, axis=1, keepdims=True)
        obs_std = np.nanstd(obs_values, axis=1, ddof=1, keepdims=True)
        obs_std[obs_std == 0] = np.nan
        obs_z = (obs_values - obs_mean) / obs_std
        mod_mean, mod_std = _grid_stats_from_ensemble_mean(mod_values)
        mod_z = (mod_values - mod_mean) / mod_std
    else:
        obs_z = obs_values.copy()
        mod_z = mod_values.copy()

    obs_rhos = _rhos_batched(obs_z, i_by_bin, j_by_bin, time_batch=time_batch)[0]

    realizations = int(mod_z.shape[0])
    nb = len(centers)

    mod_rhos = np.full((realizations, int(mod_z.shape[1]), nb), np.nan)
    for start in tqdm(range(0, realizations, realization_batch), desc="Computing mod rhos"):
        stop = min(start + realization_batch, realizations)
        block = mod_z[start:stop]
        block_rhos = _rhos_batched(block, i_by_bin, j_by_bin, time_batch=time_batch)
        mod_rhos[start:stop, :, :] = block_rhos

    # if single bin, squeeze last axis for convenience (obs: (T,), mod: (R,T))
    if nb == 1:
        obs_rhos = obs_rhos[:, 0]
        mod_rhos = mod_rhos[:, :, 0]

    return {"lag_km": centers, "obs_rhos": obs_rhos, "mod_rhos": mod_rhos}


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default=None)
    parser.add_argument("--eval_start", type=int, default=2015)
    parser.add_argument("--eval_end", type=int, default=2023)
    parser.add_argument("--max_lag", type=float, default=3)
    parser.add_argument("--bin_width", type=float, default=1.0)
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--min_lag", type=float, default=1)
    parser.add_argument("--realization_batch", type=int, default=1)
    parser.add_argument("--time_batch", type=int, default=300)
    parser.add_argument("--out_dir", default="MSE_Analysis_Simplified/BCSR_Stats_DDIM/Correlogram_bcsr_csv/per_label_lagged_rho_1_4km")
    parser.add_argument("--obs_tas_file", default=None)
    parser.add_argument("--obs_pr_file", default=None)
    parser.add_argument("--obs_tas_var", default="TabsD")
    parser.add_argument("--obs_pr_var", default="RhiresD")
    args = parser.parse_args()



    labels = [l.strip() for l in args.labels.split(",")] if args.labels else ROW_ORDER
    loaded = load_all_pooled_masked_defaults(eval_start=args.eval_start, eval_end=args.eval_end)
    observations = _load_obs(args, loaded)

    bin_edges = np.arange(args.min_lag, args.max_lag + args.bin_width, args.bin_width)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    for label in labels:
        found_key = _match_baseline_key(loaded.data["tas"], label) or _match_baseline_key(loaded.data["pr"], label)
        if found_key is None:
            print(f"[skip] {label}")
            continue

        for variable in ("tas", "pr"):
            mod_da = loaded.data[variable].get(found_key)
            if mod_da is None:
                print(f"[warn] {found_key} missing {variable}; skipping")
                continue

            target_E = 3 if "DDIM" not in found_key else 30
            mod_da = align_realizations(mod_da, target=target_E, method="repeat")
            print(f"[info] Aligning {found_key} realisations to target {target_E}")

            res = lagged_rho(
                observations[variable],
                mod_da,
                bin_edges,
                mask=loaded.hr_mask,
                standardize=args.standardize,
                realization_batch=args.realization_batch,
                time_batch=args.time_batch,
            )

            safe_label = found_key.replace(" ", "_")
            np.savez_compressed(
                out / f"lagged_rho_all_{safe_label}_{variable}.npz",
                lag_km=res["lag_km"],
                obs_rhos=res["obs_rhos"],
                mod_rhos=res["mod_rhos"],
            )
            print(f"[ok] {found_key} | {variable}")


if __name__ == "__main__":
    main()