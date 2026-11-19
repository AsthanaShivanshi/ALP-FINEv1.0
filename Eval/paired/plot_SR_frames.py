import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.compression"] = 5

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm

from plotstyle import apply_paper_style, get_variable_cmap

warnings.filterwarnings("ignore", category=UserWarning, module="cartopy")


# Run as: IDX1 , IDX2, IDX3

#python Analysis/Paper_Stats/plot_SR_frames.py --variable tas --indices 580 1250 3010

#python Analysis/Paper_Stats/plot_SR_frames.py --variable pr --indices 190 950 3010

TIME_SLICE = slice("2015-01-01", "2023-12-31")


DATA_SOURCES_PRECIP = {
    "Observations": {
        "file": "data_1971_2023/HR_files_full/RhiresD_1971_2023.nc",
        "var": "RhiresD",
        "sample": None,
    },


    "Coarse": {
        "file": "../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/RhiresD_step2_coarse.nc",
        "var": "RhiresD",
        "sample": None,
    },


    "Bilinear": {
        "file": "../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/RhiresD_step3_interp_bilinear.nc",
        "var": "RhiresD",
        "sample": None,
    },


    "UNet": {
        "file": "../Downscaling_Models/DDIM_conditional_simplified/DDIM_downscaled_outputs/unet_downscaled_test_set_2015_2023.nc",
        "var": "precip",
        "sample": None,
    },


    "Sample_2 (CFM)": {
        "file": "../Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs/L2_fm_downscaled_test_set_allframes_steps10_samples15.nc",
        "var": "precip",
        "sample": 1,
    },


    "Sample_5 (CFM)": {
        "file": "../Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs/L2_fm_downscaled_test_set_allframes_steps10_samples15.nc",
        "var": "precip",
        "sample": 4,
    },


    "Sample_10 (CFM)": {
        "file": "../Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs/L2_fm_downscaled_test_set_allframes_steps10_samples15.nc",
        "var": "precip",
        "sample": 9,
    },
}


DATA_SOURCES_TEMP = {
    "Observations": {
        "file": "data_1971_2023/HR_files_full/TabsD_1971_2023.nc",
        "var": "TabsD",
        "sample": None,
    },


    "Coarse": {
        "file": "../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/TabsD_step2_coarse.nc",
        "var": "TabsD",
        "sample": None,
    },


    "Bilinear": {
        "file": "../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/TabsD_step3_interp_bilinear.nc",
        "var": "TabsD",
        "sample": None,
    },


    "UNet": {
        "file": "../Downscaling_Models/DDIM_conditional_simplified/DDIM_downscaled_outputs/unet_downscaled_test_set_2015_2023.nc",
        "var": "temp",
        "sample": None,
    },


    "Sample_1 (CFM)": {
        "file": "../Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs/L2_fm_downscaled_test_set_allframes_steps10_samples15.nc",
        "var": "temp",
        "sample": 1,
    },
    "Sample_5 (CFM)": {
        "file": "../Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs/L2_fm_downscaled_test_set_allframes_steps10_samples15.nc",
        "var": "temp",
        "sample": 4,
    },
    "Sample_10 (CFM)": {
        "file": "../Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs/L2_fm_downscaled_test_set_allframes_steps10_samples15.nc",
        "var": "temp",
        "sample": 9,
    },
}


VARIABLE_CONFIG = {
    "pr": {
        "name": "Precipitation",
        "cmap": get_variable_cmap("precip"),
        "vmin": 0,
        "vmax": 20,
        "unit": r"Precipitation mm day$^{-1}$",
    },
    "tas": {
        "name": "Temperature",

        "cmap": plt.get_cmap("coolwarm"),
        "vmin": -20,
        "vmax": 20,
        "norm": TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20),
        "unit": "Temperature (°C/day)",
    },
}


def load_mask(path: str) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        if "TabsD" in ds.data_vars:
            return ds["TabsD"].load()

        first_var = next(iter(ds.data_vars))
        return ds[first_var].load()


def get_data_sources(variable: str):
    if variable == "pr":
        return DATA_SOURCES_PRECIP
    if variable == "tas":
        return DATA_SOURCES_TEMP

    raise ValueError(f"Unknown variable: {variable}")


def get_date_labels(data_sources, indices):
    observations = data_sources.get("Observations")

    if observations is None or not Path(observations["file"]).exists():
        return [f"Index {i}" for i in indices]

    with xr.open_dataset(observations["file"]) as ds:
        data = ds[observations["var"]].sel(time=TIME_SLICE)
        labels = []

        for index in indices:
            if 0 <= index < data.sizes["time"]:
                date = data.time.isel(time=index).values
                labels.append(np.datetime_as_string(date, unit="D"))
            else:
                labels.append(f"Index {index}")

    return labels


def load_frame(source_name, source_cfg, index, mask_hr, mask_lr):
    file_path = source_cfg["file"]
    variable_name = source_cfg["var"]
    sample_index = source_cfg["sample"]

    with xr.open_dataset(file_path) as ds:
        data = ds[variable_name].sel(time=TIME_SLICE).astype("float32")
        n_time = data.sizes["time"]

        frame = data.isel(time=index).values

    if frame.ndim == 3:
        if sample_index is not None:
            frame = frame[sample_index]
        else:
            frame = np.nanmean(frame, axis=0)

    mask = mask_lr if source_name == "Coarse" else mask_hr
    frame = np.ma.masked_invalid(np.where(mask.values, frame, np.nan))

    return frame, mask["lat"].values, mask["lon"].values


def style_map_axis(ax):
    ax.coastlines(resolution="10m", linewidth=0.7, color="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.55, edgecolor="#333333")
    ax.set_extent([5.8, 10.6, 45.7, 47.9], crs=ccrs.PlateCarree())
    ax.axis("off")


def add_ground_truth_border(ax):
    ax.add_patch(
        FancyBboxPatch(
            (0.012, 0.012),
            0.976,
            0.976,
            transform=ax.transAxes,
            boxstyle="round,pad=0.018,rounding_size=0.045",
            fill=False,
            edgecolor="#222222",
            linewidth=1.8,
            linestyle=(0, (1.2, 2.2)),
            zorder=20,
            clip_on=False,
        )
    )


def plot_sr_frames(variable, indices, output_dir="MSE_Analysis_Simplified/Paper_Stats/Figures"):

    apply_paper_style()

    data_sources = get_data_sources(variable)
    variable_config = VARIABLE_CONFIG[variable]

    mask_hr = load_mask(
        "../Downscaling_Models/Dataset_Setup_I_Chronological_12km/Swiss_Mask_HR.nc"
    )
    mask_lr = load_mask(
        "../Downscaling_Models/Dataset_Setup_I_Chronological_12km/Swiss_Mask_LR.nc"
    )

    row_names = [
        source_name
        for source_name in data_sources
        if source_name != "Observations"
    ] + ["Observations"]

    row_display_names = {
        "Observations": "Ground truth (OBS)",
    }

    date_labels = get_date_labels(data_sources, indices)
    n_rows = len(row_names)
    n_cols = len(indices)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.8 * n_cols, 3.65 * n_rows),
        subplot_kw={"projection": ccrs.PlateCarree()},
        squeeze=False,
        facecolor="white",
    )

    fig.subplots_adjust(
        left=0.13,
        right=0.985,
        top=0.95,
        bottom=0.11,
        wspace=0.035,
        hspace=0.12,
    )

    mesh = None

    for row_index, source_name in enumerate(row_names):
        for column_index, index in enumerate(indices):
            ax = axes[row_index, column_index]

            frame, lat, lon = load_frame(
                source_name,
                data_sources[source_name],
                index,
                mask_hr,
                mask_lr,
            )

            if frame is None:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="#b22222",
                    fontweight="bold",
                )
                ax.axis("off")
                continue

            # use norm if provided (applies to temperature only)
            norm = variable_config.get("norm")
            if norm is not None:
                mesh = ax.pcolormesh(
                    lon,
                    lat,
                    frame,
                    cmap=variable_config["cmap"],
                    norm=norm,
                    shading="auto",
                    transform=ccrs.PlateCarree(),
                    rasterized=True,
                )
            else:
                mesh = ax.pcolormesh(
                    lon,
                    lat,
                    frame,
                    cmap=variable_config["cmap"],
                    vmin=variable_config["vmin"],
                    vmax=variable_config["vmax"],
                    shading="auto",
                    transform=ccrs.PlateCarree(),
                    rasterized=True,
                )

            style_map_axis(ax)

            if row_index == 0:
                ax.set_title(
                    date_labels[column_index],
                    fontsize=16,
                    fontweight="bold",
                    color="#222222",
                    pad=10,
                )

            if column_index == 0:

                letter = chr(ord("a") + row_index)
                ax.text(
                    -0.185,
                    1.02,
                    f"{letter})",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=16,
                    fontweight="bold",
                    color="#222222",
                )

                label = row_display_names.get(source_name, source_name)
                ax.text(
                    -0.085,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    #rotation=90,
                    va="center",
                    ha="right",
                    fontsize=16,
                    fontweight="bold" if source_name == "Observations" else "normal",
                    color="#222222",
                )

            if source_name == "Observations":
                add_ground_truth_border(ax)

    if mesh is not None:
        colorbar = fig.colorbar(
            mesh,
            ax=axes.ravel().tolist(),
            orientation="horizontal",
            fraction=0.032,
            pad=0.065,
            aspect=55,
        )

        colorbar.set_label(
            variable_config["unit"],
            fontsize=14,
            fontweight="bold",
            labelpad=8,
        )
        colorbar.ax.tick_params(
            labelsize=12,
            length=4,
            width=0.8,
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / (
        f"Samples_SR_{variable}_{'-'.join(map(str, indices))}.pdf"
    )

    fig.savefig(
        output_file,
        dpi=400,
        pad_inches=0.12,
        facecolor="white",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot SR frames for multiple baselines and time indices"
    )
    parser.add_argument(
        "--variable",
        type=str,
        required=True,
        choices=["pr", "tas"],
        help="Variable to plot: pr or tas",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs=3,
        required=True,
        metavar=("IDX1", "IDX2", "IDX3"),
        help="Three time indices",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="MSE_Analysis_Simplified/Paper_Stats/Figures",
        help="Output directory",
    )

    args = parser.parse_args()
    plot_sr_frames(args.variable, args.indices, args.output_dir)


if __name__ == "__main__":
    main()