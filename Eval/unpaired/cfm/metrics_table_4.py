from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.ticker import ScalarFormatter

import config
from PSS import pss_gridwise_spatial_mean
from mbe import mbe_gridwise_spatial_mean

from RAPSD import (
    BC_COLOR,
    LS_BY_STAGE,
    MODEL_COLORS,
    MODEL_STYLES,
    EPS,
    PRECIP_MIN_MEAN,
    LEFT_TICKS_KM,
    RIGHT_TICKS_KM,
    RATIO_YLIM,
    WL_BREAK_KM,
    WL_LEFT_MAX_KM,
    WL_MIN_KM,
    _add_x_break_marks,
    _format_broken_pair,
    ralsd,
    rapsd,
    wavenumber_to_wavelength_km,
)

from load_means import load_all_means_masked, GCM_CHAINS



from load_pooled import (
    ROW_ORDER,
    _sanitize,
    _subset_years,
    apply_mask_exact,
    load_all_pooled_masked,
)

SAMPLE_DIMS = ("member", "sample", "samples")


 #

def _norm_name(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def _model_style(name: str) -> dict:
    norm = _norm_name(name)
    key = next((k for k in MODEL_STYLES if _norm_name(k) == norm), name)
    sty = dict(MODEL_STYLES.get(key, {}))
    sty.setdefault("color", MODEL_COLORS.get(key, "C0"))
    sty.setdefault("lw", 1.8)
    sty.setdefault("ls", "-")
    return sty


def _resolve_baseline_da(data_map: dict[str, xr.DataArray], baseline: str):
    if baseline in data_map:
        return data_map[baseline]

    target = _norm_name(baseline)
    for k, v in data_map.items():
        if _norm_name(k) == target:
            return v

    cands = [
        (k, v) for k, v in data_map.items()
        if target in _norm_name(k) or _norm_name(k) in target
    ]
    if not cands:
        return None
    cands.sort(key=lambda kv: len(_norm_name(kv[0])), reverse=True)
    return cands[0][1]


def _resolve_sample_dim(da: xr.DataArray) -> str | None:
    return next((d for d in SAMPLE_DIMS if d in da.dims), None)


def _to_wavelength(k, ps, shape, grid_spacing_km):
    wl = wavenumber_to_wavelength_km(k, shape, grid_spacing_km)
    keep = np.isfinite(wl) & (wl >= 2.0 * grid_spacing_km)
    wl, ps = wl[keep], ps[keep]
    order = np.argsort(wl)
    return wl[order], ps[order]


def _write_table(table: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    table.reindex(ROW_ORDER).to_csv(out, float_format="%.3f")


def _resolve_means_root(path_str: str) -> Path:
    p = Path(path_str)
    for cand in (p, p.parent / "Ensmeans", p.parent / "EnsMeans"):
        if cand.exists():
            return cand
    return p



def _load_obs(args, loaded) -> dict[str, xr.DataArray]:
    with xr.open_dataset(args.obs_tas_file, chunks={"time": 365}) as ds:
        obs_tas = _sanitize(ds[args.obs_tas_var], "tas").load()
    with xr.open_dataset(args.obs_pr_file, chunks={"time": 365}) as ds:
        obs_pr = _sanitize(ds[args.obs_pr_var], "pr").load()

    return {
        "tas": apply_mask_exact(
            _subset_years(obs_tas, args.eval_start, args.eval_end), loaded.hr_mask
        ),
        "pr": apply_mask_exact(
            _subset_years(obs_pr, args.eval_start, args.eval_end), loaded.hr_mask
        ),
    }


def _iter_baselines(loaded, obs_eval: xr.DataArray, var: str):
    available = loaded.data.get(var, {})
    for baseline in ROW_ORDER:
        pred = _resolve_baseline_da(available, baseline)
        if pred is None:
            continue
        pred_eval, ref_eval = xr.align(pred, obs_eval, join="inner")
        if pred_eval.sizes.get("time", 0) == 0:
            continue
        yield baseline, pred_eval, ref_eval



def _compute_mbe_for_var(loaded, obs_eval, var: str) -> pd.DataFrame:
    cols = GCM_CHAINS + ["Mean"]
    table = pd.DataFrame(index=ROW_ORDER, columns=cols, dtype=float)
    available = loaded.data.get(var, {})
    for baseline in ROW_ORDER:
        model_dict = available.get(baseline, {})
        if not model_dict:
            continue
        vals = []
        for model in GCM_CHAINS:
            da = model_dict.get(model)
            if da is None:
                continue
            pred, ref = xr.align(da, obs_eval, join="inner")
            if pred.sizes.get("time", 0) == 0:
                continue
            v = float(mbe_gridwise_spatial_mean(pred, ref))
            table.loc[baseline, model] = v
            vals.append(v)
        if vals:
            table.loc[baseline, "Mean"] = float(np.nanmean(vals))
    return table


def _compute_pss_for_var(args, loaded, obs_eval, var: str) -> pd.DataFrame:
    table = pd.DataFrame(index=ROW_ORDER, columns=["PSS"], dtype=float)
    for baseline, pred, ref in _iter_baselines(loaded, obs_eval, var):
        table.loc[baseline, "PSS"] = pss_gridwise_spatial_mean(
            pred, ref, nbins=args.nbins, mode="pooled"
        )
    return table


def _rapsd_worker(args: tuple) -> tuple:
    """Picklable worker: compute rapsd for one baseline from a numpy array."""
    name, arr, dim_names, sample_dim_name, min_mean = args
    import xarray as xr
    from RAPSD import rapsd as _rapsd
    da = xr.DataArray(arr, dims=dim_names)
    k, ps = _rapsd(da, time_dim="time", sample_dim=sample_dim_name,
                   min_frame_mean=min_mean, desc=name)
    return name, k, ps


def _compute_ralsd_for_var(loaded, obs_eval, var: str):
    table = pd.DataFrame(index=ROW_ORDER, columns=["RALSD"], dtype=float)
    min_mean = PRECIP_MIN_MEAN if var == "pr" else None

    spatial_dims = [d for d in obs_eval.dims if d != "time"]
    field_shape = tuple(int(obs_eval.sizes[d]) for d in spatial_dims[-2:])

    k_ref, ps_ref = rapsd(
        obs_eval, time_dim="time", min_frame_mean=min_mean, desc=f"RAPSD obs {var}"
    )

    jobs: list[tuple] = []
    for baseline, pred, _ in _iter_baselines(loaded, obs_eval, var):
        sd = _resolve_sample_dim(pred)
        jobs.append((baseline, np.asarray(pred.values, dtype=np.float32), pred.dims, sd, min_mean))

    spectra: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    n_workers = min(len(jobs), os.cpu_count() or 1)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_rapsd_worker, j): j[0] for j in jobs}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                name, k_mod, ps_mod = fut.result()
                score = ralsd(k_ref, ps_ref, k_mod, ps_mod)
                table.loc[name, "RALSD"] = score
                spectra[name] = (k_mod, ps_mod, score)
                print(f"[rapsd] {name} ({var}): RALSD={score:.3f} dB")
            except Exception as exc:
                print(f"[rapsd] {name} ({var}): FAILED — {exc}")

    return table, (k_ref, ps_ref), spectra, field_shape



def _split_legend(fig, handles, *, anchor_y=-0.02, fontsize=12):
    stages = ["Bilinear", "U-Net", "CFM", "fine-scale EQM"]
    ls_handles = [
        mlines.Line2D([], [], color="black", ls=LS_BY_STAGE[s], lw=1.6) for s in stages
    ]
    if "OBS" in handles:
        stages.insert(0, "OBS")
        ls_handles.insert(0, mlines.Line2D([], [], color="black", ls="-", lw=2.6))

    bcs = list(BC_COLOR)
    color_handles = [mlines.Line2D([], [], color=BC_COLOR[b], ls="-", lw=2.6) for b in bcs]

    fig.legend(ls_handles, stages, loc="lower center", ncol=1, fontsize=fontsize,
               frameon=False, title="Downscaling stage",
               bbox_to_anchor=(0.34, anchor_y))
    fig.legend(color_handles, bcs, loc="lower center", ncol=1, fontsize=fontsize,
               frameon=False, title="Bias correction",
               bbox_to_anchor=(0.60, anchor_y))


def _draw_panel(axs, ref, spectra, shape, styles, handles, *,
                var_label, show_power_ylabel, show_ratio_ylabel, grid_spacing_km):
    ax_tl, ax_tr, ax_bl, ax_br = axs
    k_ref, ps_ref = ref
    wl_ref, ps_ref_wl = _to_wavelength(k_ref, ps_ref, shape, grid_spacing_km)

    for ax in (ax_tl, ax_tr):
        if wl_ref.size:
            (h_obs,) = ax.semilogy(wl_ref, ps_ref_wl, color="black", lw=2.6,
                                   ls="-", zorder=10, label="OBS")
            handles.setdefault("OBS", h_obs)

        for baseline, (k_mod, ps_mod, _) in spectra.items():
            wl_m, ps_m = _to_wavelength(k_mod, ps_mod, shape, grid_spacing_km)
            if not wl_m.size:
                continue
            (h,) = ax.semilogy(wl_m, ps_m, **styles[baseline])
            handles.setdefault(baseline, h)

        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    for ax in (ax_bl, ax_br):
        ax.axhline(1.0, color="black", lw=1.0, zorder=3)
        for baseline, (k_mod, ps_mod, _) in spectra.items():
            if not (k_ref.size and k_mod.size):
                continue
            k_grid = k_ref[: min(k_ref.size, k_mod.size)]
            ps_r = np.interp(k_grid, k_ref, ps_ref)
            ps_m = np.interp(k_grid, k_mod, ps_mod)
            wl_g, ratio = _to_wavelength(
                k_grid, ps_m / np.maximum(ps_r, EPS), shape, grid_spacing_km
            )
            ax.plot(wl_g, ratio, **styles[baseline])
        ax.set_ylim(*RATIO_YLIM)

    for ax, is_left in ((ax_tl, True), (ax_tr, False), (ax_bl, True), (ax_br, False)):
        ax.grid(True, which="major", alpha=0.22, ls=":")
        ax.minorticks_on()
        ax.set_xlim((WL_LEFT_MAX_KM, WL_BREAK_KM) if is_left else (WL_BREAK_KM, WL_MIN_KM))
        ax.tick_params(axis="both", labelsize=10.5)
        ax.set_facecolor("white")

        ticks = LEFT_TICKS_KM if is_left else RIGHT_TICKS_KM
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(v)) for v in ticks], fontsize=10)

    ax_tl.set_title(var_label, fontsize=14, fontweight="bold", loc="left")
    if show_power_ylabel:
        ax_tl.set_ylabel("Power", fontsize=12)
    if show_ratio_ylabel:
        ax_bl.set_ylabel("Model / Obs", fontsize=12)
    ax_bl.set_xlabel("Wavelength (km)", fontsize=12, loc="right")

    _format_broken_pair(ax_tl, ax_tr, show_ylabel=show_power_ylabel, show_xticklabels=False)
    _format_broken_pair(ax_bl, ax_br, show_ylabel=show_ratio_ylabel, show_xticklabels=True)
    _add_x_break_marks(ax_tl, ax_tr)
    _add_x_break_marks(ax_bl, ax_br)

    txt = "RALSD (dB)\n" + "\n".join(
        f"{n:<12s}{s:6.3f}" for n, (_, _, s) in spectra.items() if np.isfinite(s)
    )
    ax_tr.text(0.97, 0.97, txt, transform=ax_tr.transAxes, fontsize=9.5,
               family="monospace", va="top", ha="right",
               bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9, ec="0.85"))


def _plot_rapsd_summary(out: Path, tas_ref, tas_spectra, pr_ref, pr_spectra,
                        tas_shape, pr_shape, grid_spacing_km: float = 1.0) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)

    PLOT_ORDER = [
        "EQM + Bilinear",
        "EQM + Bilinear + U-Net",
        "EQM + Bilinear + U-Net + CFM",
        "fine-scale EQM",
    ]

    tas_spectra = {k: v for k, v in tas_spectra.items() if k in PLOT_ORDER}
    pr_spectra = {k: v for k, v in pr_spectra.items() if k in PLOT_ORDER}

    fig = plt.figure(figsize=(16.5, 11.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.7, 1.0, 1.7],
                          height_ratios=[2.7, 1.15], wspace=0.08, hspace=0.14)

    ax_t0, ax_b0 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    ax_t1 = fig.add_subplot(gs[0, 1], sharey=ax_t0)
    ax_b1 = fig.add_subplot(gs[1, 1], sharey=ax_b0)
    ax_t2, ax_b2 = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2], sharey=ax_b0)
    ax_t3 = fig.add_subplot(gs[0, 3], sharey=ax_t2)
    ax_b3 = fig.add_subplot(gs[1, 3], sharey=ax_b0)

    styles = {n: _model_style(n) for n in dict.fromkeys([*tas_spectra, *pr_spectra])}
    handles: dict[str, plt.Line2D] = {}

    panels = [
        ("Temperature", tas_ref, tas_spectra, tas_shape,
         (ax_t0, ax_t1, ax_b0, ax_b1), True, True),
        ("Precipitation", pr_ref, pr_spectra, pr_shape,
         (ax_t2, ax_t3, ax_b2, ax_b3), False, False),
    ]
    for var_label, ref, spectra, shape, axs, pow_yl, rat_yl in panels:
        _draw_panel(axs, ref, spectra, shape, styles, handles,
                    var_label=var_label, show_power_ylabel=pow_yl,
                    show_ratio_ylabel=rat_yl, grid_spacing_km=grid_spacing_km)

    _split_legend(fig, handles, anchor_y=-0.02, fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.94, bottom=0.20)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] saved RAPSD summary  {out}")


def _parse_args():
    base = Path(config.BASE_DIR)
    ds_root = base / "data/preprocessed"

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mbe", "pss", "rapsd"], required=True)
    ap.add_argument("--ens_root", default=str(base / "RCM_pipeline"))
    ap.add_argument("--ens_means_root", default=str(base / "RCM_pipeline/Ensmeans_CFM"))
    ap.add_argument("--obs_tas_file", default=str(ds_root / "TabsD_step1_latlon.nc"))
    ap.add_argument("--obs_pr_file", default=str(ds_root / "RhiresD_step1_latlon.nc"))
    ap.add_argument("--obs_tas_var", default="TabsD")
    ap.add_argument("--obs_pr_var", default="RhiresD")
    ap.add_argument("--mask_hr_file", default=str(ds_root / "Swiss_Mask_HR.nc"))
    ap.add_argument("--mask_hr_var", default="TabsD")
    ap.add_argument("--eval_start", type=int, default=2015)
    ap.add_argument("--eval_end", type=int, default=2023)
    ap.add_argument("--nbins", type=int, default=50)
    ap.add_argument("--mbe_csv", default="Tables/metrics_mbe.csv")
    ap.add_argument("--pss_csv", default="Tables/metrics_pss.csv")
    ap.add_argument("--ralsd_csv", default="Tables/metrics_rapsd.csv")
    ap.add_argument("--rapsd_plot_dir", default="Figures")
    ap.add_argument("--grid_spacing_km", type=float, default=1.0,
                    help="HR grid spacing in km (used for the wavelength axis)")
    ap.add_argument("--verbose_loader", action="store_true")

    args = ap.parse_args()
    if args.eval_start > args.eval_end:
        raise ValueError("eval_start must be <= eval_end")
    return args


def main() -> None:
    args = _parse_args()

    loader_kw = dict(
        mask_hr_file=args.mask_hr_file,
        mask_hr_var=args.mask_hr_var,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        variables=["tas", "pr"],
        verbose=args.verbose_loader,
    )

    if args.mode == "mbe":
        loaded = load_all_means_masked(ensmeans_cfm_root=_resolve_means_root(args.ens_means_root), **loader_kw)
    else:
        loaded = load_all_pooled_masked(ens_root=args.ens_root, **loader_kw)

    obs_map = _load_obs(args, loaded)
    out = pd.DataFrame(index=ROW_ORDER)

    if args.mode == "mbe":
        tas_mbe = _compute_mbe_for_var(loaded, obs_map["tas"], "tas")
        pr_mbe = _compute_mbe_for_var(loaded, obs_map["pr"], "pr")
        for col in tas_mbe.columns:
            out[f"tas_{col}"] = tas_mbe[col]
        for col in pr_mbe.columns:
            out[f"pr_{col}"] = pr_mbe[col]
        _write_table(out, Path(args.mbe_csv))
        print(f"[ok] wrote {args.mbe_csv}")
        return

    if args.mode == "pss":
        out["tas_PSS"] = _compute_pss_for_var(args, loaded, obs_map["tas"], "tas")["PSS"]
        out["pr_PSS"] = _compute_pss_for_var(args, loaded, obs_map["pr"], "pr")["PSS"]
        _write_table(out, Path(args.pss_csv))
        print(f"[ok] wrote {args.pss_csv}")
        return

    tas_ralsd, tas_ref, tas_spectra, tas_shape = _compute_ralsd_for_var(
        loaded, obs_map["tas"], "tas"
    )
    pr_ralsd, pr_ref, pr_spectra, pr_shape = _compute_ralsd_for_var(
        loaded, obs_map["pr"], "pr"
    )

    out["tas_RALSD"] = tas_ralsd["RALSD"]
    out["pr_RALSD"] = pr_ralsd["RALSD"]
    _write_table(out, Path(args.ralsd_csv))
    print(f"[ok] wrote {args.ralsd_csv}")

    _plot_rapsd_summary(
        out=Path(args.rapsd_plot_dir) / "rapsd_summary_only_EQM.png",
        tas_ref=tas_ref,
        tas_spectra=tas_spectra,
        pr_ref=pr_ref,
        pr_spectra=pr_spectra,
        tas_shape=tas_shape,
        pr_shape=pr_shape,
        grid_spacing_km=args.grid_spacing_km,
    )


if __name__ == "__main__":
    main()
