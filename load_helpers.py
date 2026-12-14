import io
from unittest.mock import patch

import matplotlib.pyplot as plt
import xarray as xr
import cartopy.crs as ccrs
from IPython.display import Image, display

from plot_SR_frames import load_frame, style_map_axis, add_ground_truth_border, VARIABLE_CONFIG
from plotstyle import apply_paper_style

_PR_OBS       = "selected_timesteps_processed_RhiresD_1971_2023.nc"
_PR_COARSE    = "selected_timesteps_processed_RhiresD_step2_coarse.nc"
_PR_BILINEAR  = "selected_timesteps_processed_RhiresD_step3_interp_bilinear.nc"
_TAS_OBS      = "selected_timesteps_processed_TabsD_1971_2023.nc"
_TAS_COARSE   = "selected_timesteps_processed_TabsD_step2_coarse.nc"
_TAS_BILINEAR = "selected_timesteps_processed_TabsD_step3_interp_bilinear.nc"
_UNET         = "selected_timesteps_unet_downscaled_test_set_2015_2023.nc"
_CFM          = "L2_fm_downscaled_test_set_allframes_steps10_samples15.nc"
_MASK         = "processed_Swiss_Mask_HR.nc"


def _show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    display(Image(buf.read()))
    plt.close(fig)


def capture_and_show(fn):
    before = set(plt.get_fignums())
    with patch.object(plt, "close", lambda *a: None):
        fn()
    for n in set(plt.get_fignums()) - before:
        _show(plt.figure(n))


def show_sr_frames(variable, indices, subset):
    sources = {
        "pr": {
            "Observations":    {"file": f"{subset}/{_PR_OBS}",       "var": "RhiresD", "sample": None},
            "Coarse":          {"file": f"{subset}/{_PR_COARSE}",    "var": "RhiresD", "sample": None},
            "Bilinear":        {"file": f"{subset}/{_PR_BILINEAR}",  "var": "RhiresD", "sample": None},
            "UNet":            {"file": f"{subset}/{_UNET}",         "var": "precip",  "sample": None},
            "Sample_2 (CFM)":  {"file": f"{subset}/{_CFM}",         "var": "precip",  "sample": 1},
            "Sample_10 (CFM)": {"file": f"{subset}/{_CFM}",         "var": "precip",  "sample": 9},
        },
        "tas": {
            "Observations":    {"file": f"{subset}/{_TAS_OBS}",      "var": "TabsD",   "sample": None},
            "Coarse":          {"file": f"{subset}/{_TAS_COARSE}",   "var": "TabsD",   "sample": None},
            "Bilinear":        {"file": f"{subset}/{_TAS_BILINEAR}", "var": "TabsD",   "sample": None},
            "UNet":            {"file": f"{subset}/{_UNET}",         "var": "temp",    "sample": None},
            "Sample_1 (CFM)":  {"file": f"{subset}/{_CFM}",         "var": "temp",    "sample": 1},
            "Sample_10 (CFM)": {"file": f"{subset}/{_CFM}",         "var": "temp",    "sample": 9},
        },
    }[variable]
    vcfg = VARIABLE_CONFIG[variable]

    mask_ds       = xr.open_dataset(f"{subset}/{_MASK}")
    mask_hr       = mask_ds[next(iter(mask_ds.data_vars))].load()
    cf            = f"{subset}/{_PR_COARSE}" if variable == "pr" else f"{subset}/{_TAS_COARSE}"
    cv            = "RhiresD" if variable == "pr" else "TabsD"
    coarse_domain = xr.open_dataset(cf)[cv].isel(time=0).load()

    row_names  = [s for s in sources if s != "Observations"] + ["Observations"]
    row_labels = {"Observations": "Ground truth (OBS)"}
    n_rows, n_cols = len(row_names), len(indices)

    apply_paper_style()
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5.8 * n_cols, 3.65 * n_rows),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False, facecolor="white",
    )
    fig.subplots_adjust(left=0.20, right=0.985, top=0.95, bottom=0.11, wspace=0.035, hspace=0.12)

    mesh = None
    for ri, src in enumerate(row_names):
        for ci, idx in enumerate(indices):
            ax = axes[ri, ci]
            frame, lat, lon = load_frame(src, sources[src], idx, mask_hr, coarse_domain)
            norm = vcfg.get("norm")
            mesh = ax.pcolormesh(lon, lat, frame, cmap=vcfg["cmap"],
                **({"norm": norm} if norm else {"vmin": vcfg["vmin"], "vmax": vcfg["vmax"]}),
                shading="auto", transform=ccrs.PlateCarree(), rasterized=True)
            style_map_axis(ax)
            if ri == 0:
                ax.set_title(f"index {idx}", fontsize=18, fontweight="bold", color="#222222", pad=10)
            if ci == 0:
                ax.text(-0.38, 1.02, f"({chr(ord('a')+ri)})", transform=ax.transAxes,
                        va="top", ha="left", fontsize=22, fontweight="bold", color="#222222")
                ax.text(-0.14, 0.5, row_labels.get(src, src), transform=ax.transAxes,
                        va="center", ha="right", color="#222222",
                        fontsize=22, fontweight="bold" if src == "Observations" else "normal")
            if src == "Observations":
                add_ground_truth_border(ax)

    if mesh is not None:
        cb = fig.colorbar(mesh, ax=axes.ravel().tolist(), orientation="horizontal",
                          fraction=0.032, pad=0.065, aspect=55)
        cb.set_label(vcfg["unit"], fontsize=18, fontweight="bold", labelpad=10)
        cb.ax.tick_params(labelsize=16, length=4, width=0.8)
    _show(fig)
