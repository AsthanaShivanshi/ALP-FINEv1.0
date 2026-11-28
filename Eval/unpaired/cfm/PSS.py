from __future__ import annotations

import numpy as np
import xarray as xr

SAMPLE_DIM_CANDIDATES = ("member", "sample", "samples")


def _resolve_sample_dim(da: xr.DataArray, sample_dim: str | None = "auto") -> str | None:
    if sample_dim is None:
        return None

    if sample_dim != "auto":
        if sample_dim not in da.dims:
            raise ValueError(f"sample dimension '{sample_dim}' not found in dims={da.dims}")
        return sample_dim

    for d in SAMPLE_DIM_CANDIDATES:
        if d in da.dims:
            return d
    return None


def _time_sample_flattened_values(da: xr.DataArray, sample_dim: str | None, pool_sample: bool) -> np.ndarray:
    if "time" not in da.dims:
        raise ValueError("DataArray must have a 'time' dimension")

    dims = list(da.dims)
    t_ax = dims.index("time")

    if pool_sample and sample_dim is not None and sample_dim in da.dims:
        s_ax = dims.index(sample_dim)
        order = [t_ax, s_ax] + [i for i in range(da.ndim) if i not in (t_ax, s_ax)]
        vals = np.transpose(da.values, order)
        n = vals.shape[0] * vals.shape[1]
        return vals.reshape(n, *vals.shape[2:])

    order = [t_ax] + [i for i in range(da.ndim) if i != t_ax]
    vals = np.transpose(da.values, order)
    return vals.reshape(vals.shape[0], *vals.shape[1:])


def gridwise_perkins_skill_score_unpaired(a, b, nbins=50, min_count=5):
    """Vectorized PSS: processes all gridpoints simultaneously instead of looping."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("Inputs must be at least 2D: (samples, spatial...)")
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Spatial shapes do not match: {a.shape[1:]} vs {b.shape[1:]}")

    spatial_shape = a.shape[1:]
    n_pix = int(np.prod(spatial_shape))
    n_a, n_b = a.shape[0], b.shape[0]

    a_flat = a.reshape(n_a, n_pix)   # (n_a, n_pix)
    b_flat = b.reshape(n_b, n_pix)   # (n_b, n_pix)

    fin_a = np.isfinite(a_flat)
    fin_b = np.isfinite(b_flat)
    good = (fin_a.sum(axis=0) > min_count) & (fin_b.sum(axis=0) > min_count)  # (n_pix,)

    if not good.any():
        return np.full(spatial_shape, np.nan)

    # Per-pixel min/max (NaN-safe)
    with np.errstate(invalid="ignore"):
        vmin = np.fmin(
            np.where(fin_a, a_flat, np.inf).min(axis=0),
            np.where(fin_b, b_flat, np.inf).min(axis=0),
        )
        vmax = np.fmax(
            np.where(fin_a, a_flat, -np.inf).max(axis=0),
            np.where(fin_b, b_flat, -np.inf).max(axis=0),
        )

    near_equal = np.isclose(vmin, vmax)
    vmax = np.where(near_equal, vmin + 1e-6, vmax)
    good &= ~near_equal

    # Normalize to [0, 1] per pixel — equivalent to per-pixel uniform bin edges
    span = np.where(good, vmax - vmin, 1.0)
    a_norm = (a_flat - vmin) / span          # (n_a, n_pix)
    b_norm = (b_flat - vmin) / span          # (n_b, n_pix)

    a_ok = fin_a & (a_norm >= 0.0) & (a_norm <= 1.0)
    b_ok = fin_b & (b_norm >= 0.0) & (b_norm <= 1.0)

    # Bin index in [0, nbins-1]  (floor(x*nbins) == np.histogram uniform bins)
    a_bin = np.clip(np.floor(a_norm * nbins).astype(np.int32), 0, nbins - 1)
    b_bin = np.clip(np.floor(b_norm * nbins).astype(np.int32), 0, nbins - 1)

    # Accumulate counts: 50 numpy broadcasts over (n_samples, n_pix) instead of
    # 600 Python-level histogram calls
    hist_a = np.zeros((nbins, n_pix), dtype=np.float64)
    hist_b = np.zeros((nbins, n_pix), dtype=np.float64)
    for k in range(nbins):
        hist_a[k] = np.sum((a_bin == k) & a_ok, axis=0)
        hist_b[k] = np.sum((b_bin == k) & b_ok, axis=0)

    sa = hist_a.sum(axis=0)   # (n_pix,)
    sb = hist_b.sum(axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        ha = np.where(sa > 0, hist_a / sa, 0.0)
        hb = np.where(sb > 0, hist_b / sb, 0.0)

    pss_flat = np.minimum(ha, hb).sum(axis=0)
    pss_flat = np.where(good & (sa > 0) & (sb > 0), pss_flat, np.nan)
    return pss_flat.reshape(spatial_shape)


def _single_sample_pss_gridwise_spatial_mean(pred, ref, nbins=50):
    pred, ref = xr.align(pred, ref, join="inner")
    if pred.sizes.get("time", 0) == 0 or ref.sizes.get("time", 0) == 0:
        return np.nan

    a = _time_sample_flattened_values(pred, sample_dim=None, pool_sample=False)
    b = _time_sample_flattened_values(ref, sample_dim=None, pool_sample=False)

    pss_map = gridwise_perkins_skill_score_unpaired(a, b, nbins=nbins)
    return float(np.nanmean(pss_map))


def _pooled_pss_gridwise_spatial_mean(pred, ref, nbins=50, sample_dim="auto"):
    pred, ref = xr.align(pred, ref, join="inner")
    if pred.sizes.get("time", 0) == 0 or ref.sizes.get("time", 0) == 0:
        return np.nan

    sd_pred = _resolve_sample_dim(pred, sample_dim)
    sd_ref = _resolve_sample_dim(ref, "auto")

    a = _time_sample_flattened_values(pred, sample_dim=sd_pred, pool_sample=True)
    b = _time_sample_flattened_values(ref, sample_dim=sd_ref, pool_sample=True)

    pss_map = gridwise_perkins_skill_score_unpaired(a, b, nbins=nbins)
    return float(np.nanmean(pss_map))


def pss_gridwise_spatial_mean(pred, ref, nbins=50, sample_dim="auto", mode="pooled"):
    if mode not in {"pooled", "per_sample_mean"}:
        raise ValueError("mode must be one of {'pooled', 'per_sample_mean'}")

    if mode == "pooled":
        return _pooled_pss_gridwise_spatial_mean(pred, ref, nbins=nbins, sample_dim=sample_dim)

    sd = _resolve_sample_dim(pred, sample_dim)
    if sd is None:
        return _single_sample_pss_gridwise_spatial_mean(pred, ref, nbins=nbins)

    if sd in ref.dims and ref.sizes[sd] != pred.sizes[sd]:
        raise ValueError(f"sample dimension '{sd}' size mismatch: {pred.sizes[sd]} vs {ref.sizes[sd]}")

    vals = []
    for i in range(pred.sizes[sd]):
        pred_i = pred.isel({sd: i}, drop=True)
        ref_i = ref.isel({sd: i}, drop=True) if sd in ref.dims else ref
        vals.append(_single_sample_pss_gridwise_spatial_mean(pred_i, ref_i, nbins=nbins))

    arr = np.asarray(vals, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan