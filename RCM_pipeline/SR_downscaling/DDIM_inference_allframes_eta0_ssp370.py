import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import nullcontext

import config
import numpy as np
import torch
import xarray as xr
from tqdm import tqdm

sys.path.append(config.DM_DIR)
sys.path.append(config.LDM_PROJ_PATH)
sys.path.append(config.DDIM_PROJ_PATH)

from UNet.DownscalingDataModule import (
    DownscalingDataModule as UNetDataModule,
)
from DDIM_conditional.DownscalingDataModule import (
    DownscalingDataModule as DDIMDataModule,
)
from UNet.models.unet_module import DownscalingUnetLightning
from DDIM_conditional.models.unet_module import (
    DownscalingUnetLightning as DDIMTrainingUNet,
)
from DDIM_conditional.models.components.diff.conditioner import (
    AFNOConditionerNetCascade,
)
from DDIM_conditional.models.components.diff.denoiser.ddim import (
    DDIMSampler,
)
from DDIM_conditional.models.components.diff.denoiser.unet import UNetModel
from DDIM_conditional.models.diff_module import DDIMResidualContextual


NUM_SAMPLES = 10
ETA = 0.0
DDIM_STEPS = 30
SEED = 42

DEBUG= False

UNET_CKPT = f"{config.LDM_PROJ_PATH}/trained_ckpts/BILINEAR_32_lr0.001_factor0.5_pat3.ckpt"
DDIM_CKPT = f"{config.DDIM_PROJ_PATH}/trained_ckpts/BILINEAR_DDIM_L2_cosine_loss_parameterisation_v.ckpt"


def get_id(path, var_name):
    fname = os.path.basename(path)
    while fname.endswith(".nc"):
        fname = fname[:-3]
    if fname.startswith(f"{var_name}_day_"):
        return fname.replace(f"{var_name}_day_", "", 1)
    return fname.replace(f"_{var_name}_", "_", 1)


def add_year_suffix(path, y0, y1):
    root, ext = os.path.splitext(path)
    return f"{root}_{y0}-{y1}{ext}"


def year_windows(start_year, end_year):
    windows = []
    if start_year <= 2014:
        windows.append(("historical", start_year, min(end_year, 2014)))
    if end_year >= 2015:
        windows.append(("ssp370", max(start_year, 2015), end_year))
    return windows


def load_grid():
    ref_grid = f"{config.DATASETS_TRAINING_DIR}/Swiss_Mask_HR.nc"
    with xr.open_dataset(ref_grid) as ds:
        lat = ds["lat"].values
        lon = ds["lon"].values
        mask = np.isnan(ds["TabsD"].values)
    return ref_grid, lat, lon, mask


def latlon_2d(lat, lon):
    if lat.ndim == 2 and lon.ndim == 2:
        return lat, lon
    if lat.ndim == 1 and lon.ndim == 1:
        return np.meshgrid(lat, lon, indexing="ij")
    return None, None


def run_cdo_remap(ref_grid, src, dst, y0, y1):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = os.path.join(
        os.path.dirname(dst),
        f".{os.path.basename(dst)}.{os.getpid()}.{uuid.uuid4().hex}.tmp.nc",
    )

    cmd = [
        "cdo",
        "-O",
        f"remapbil,{ref_grid}",
        f"-selyear,{y0}/{y1}",
        src,
        tmp,
    ]

    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)


def apply_mask(path, var_name, mask):
    tmp = f"{path}.{os.getpid()}.tmp.nc"

    ds = xr.open_dataset(path).load()
    arr = ds[var_name].values

    m = mask
    if m.shape != arr.shape[-2:] and m.T.shape == arr.shape[-2:]:
        m = m.T

    arr[..., m] = np.nan
    ds[var_name].values[:] = arr

    ds.to_netcdf(tmp)
    ds.close()
    os.replace(tmp, path)


def load_scaling():
    with open(f"{config.DATASETS_TRAINING_DIR}/RhiresD_bilinear_scaling_params.json") as f:
        pr_params = json.load(f)
    with open(f"{config.DATASETS_TRAINING_DIR}/TabsD_bilinear_scaling_params.json") as f:
        tas_params = json.load(f)
    return pr_params, tas_params


def norm_pr(x, params):
    return (np.log(np.clip(x, 0, None) + params["epsilon"]) - params["mean"]) / params["std"]


def norm_tas(x, params):
    return (x - params["mean"]) / params["std"]


def denorm_pr(x, params):
    return np.exp(x * params["std"] + params["mean"]) - params["epsilon"]


def denorm_tas(x, params):
    return x * params["std"] + params["mean"]


def load_elevations():
    elevation_tif = f"{config.DDIM_PROJ_PATH}/elevation.tif"
    elevation_nc = f"{config.DDIM_PROJ_PATH}/elevation.nc"
    return elevation_nc, elevation_tif


def close_datasets(*dicts):
    seen = set()
    for d in dicts:
        for v in d.values():
            if id(v) in seen:
                continue
            seen.add(id(v))
            try:
                v.close()
            except Exception:
                pass


def load_unet(device):
    model = DownscalingUnetLightning(
        in_ch=3,
        out_ch=2,
        features=[64, 128, 256, 512],
        channel_names=["precip", "temp"],
    )
    ckpt = torch.load(UNET_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device).eval()


def load_ddim(device):
    denoiser = UNetModel(
        model_channels=32,
        in_channels=2,
        out_channels=2,
        num_res_blocks=2,
        attention_resolutions=[1, 2, 4],
        context_ch=[32, 64, 128],
        channel_mult=[1, 2, 4],
        conv_resample=True,
        dims=2,
        use_fp16=False,
        num_heads=2,
    )

    conditioner = AFNOConditionerNetCascade(
        autoencoder=[None, None],
        input_channels=[2, 1],
        embed_dim=[32, 32],
        analysis_depth=[3, 3],
        input_size_ratios=[1, 1],
        afno_fusion=True,
        cascade_depth=3,
        context_ch=[32, 64, 128],
    )

    ckpt_unet = torch.load(UNET_CKPT, map_location="cpu", weights_only=False)
    training_unet = DDIMTrainingUNet.load_from_checkpoint(
        UNET_CKPT, map_location="cpu", strict=False
    )
    incompatible = training_unet.load_state_dict(ckpt_unet["state_dict"], strict=False)
    missing = [k for k in incompatible.missing_keys if k != "loss_weights"]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"UNet checkpoint mismatch:\nMissing: {missing}\nUnexpected: {incompatible.unexpected_keys}"
        )
    training_unet.eval()
    training_unet.requires_grad_(False)

    ddim = DDIMResidualContextual(
        denoiser=denoiser,
        context_encoder=conditioner,
        unet_regr=training_unet.unet,
        sampler_cfg={
            "schedule": "cosine",
            "device": str(device),
            "ddim_num_steps": DDIM_STEPS,
            "ddim_eta": ETA,
        },
        timesteps=1000,
        parameterization="v",
        loss_type="l2",
        beta_schedule="cosine",
        linear_start=1e-4,
        linear_end=1e-2,
        cosine_s=8e-3,
        use_ema=True,
        ema_decay=0.9999,
        lr=1e-4,
    )

    ckpt = torch.load(DDIM_CKPT, map_location="cpu", weights_only=False)
    ddim.load_state_dict(ckpt["state_dict"], strict=True)
    ddim.to(device)
    ddim.eval()
    return ddim, DDIMSampler(ddim, device=device)


def collect_bc_pairs(bc_root, model, start_year, end_year):
    pairs = []

    for period, y0, y1 in year_windows(start_year, end_year):
        tas_files = glob.glob(
            os.path.join(bc_root, model, period, "*", "*", "*", "day", "tas", "*", "*.nc")
        )
        pr_files = glob.glob(
            os.path.join(bc_root, model, period, "*", "*", "*", "day", "pr", "*", "*.nc")
        )

        tas_files = [f for f in tas_files if "corrfx" not in os.path.basename(f)]
        pr_files = [f for f in pr_files if "corrfx" not in os.path.basename(f)]

        pr_dict = {get_id(f, "pr"): f for f in pr_files}

        for tas_path in tas_files:
            tas_id = get_id(tas_path, "tas")
            pr_path = pr_dict.get(tas_id)
            if pr_path:
                pairs.append((tas_path, pr_path, period, y0, y1))

    return pairs


def collect_bilinear_pairs(bilinear_dir, model, start_year, end_year):
    pairs = []

    for period, y0, y1 in year_windows(start_year, end_year):
        suffix = f"_{y0}-{y1}.nc"

        tas_files = glob.glob(
            os.path.join(bilinear_dir, model, period, "**", "day", "tas", "*", f"*{suffix}"),
            recursive=True,
        )
        pr_files = glob.glob(
            os.path.join(bilinear_dir, model, period, "**", "day", "pr", "*", f"*{suffix}"),
            recursive=True,
        )

        pr_dict = {get_id(f, "pr"): f for f in pr_files}

        for tas_path in tas_files:
            tas_id = get_id(tas_path, "tas")
            pr_path = pr_dict.get(tas_id)
            if pr_path:
                pairs.append((tas_path, pr_path, period, y0, y1))

    return pairs


def build_unet_datamodule(pr_path, tas_path, y0, y1, elevation_tif):
    config_dict = {
        "variables": {
            "input": {"precip": "pr", "temp": "tas"},
            "target": {"precip": "pr", "temp": "tas"},
        },
        "preprocessing": {"nan_to_num": True, "nan_value": 0.0},
    }

    input_paths = {"precip": str(pr_path), "temp": str(tas_path)}

    dm = UNetDataModule(
        train_input={},
        train_target={},
        val_input=None,
        val_target=None,
        test_input=input_paths,
        test_target=dict(input_paths),
        batch_size=1,
        num_workers=0,
        preprocessing=config_dict,
        elevation=elevation_tif,
    )
    dm.setup()
    return dm, {
        "precip": xr.open_dataset(str(pr_path)),
        "temp": xr.open_dataset(str(tas_path)),
    }


def build_ddim_datamodule(unet_file, year, elevation_nc, elevation_tif):
    config_dict = {
        "variables": {
            "input": {"precip": "precip", "temp": "temp"},
            "target": {"precip": "precip", "temp": "temp"},
        },
        "preprocessing": {"nan_to_num": True, "nan_value": 0.0},
    }

    with xr.open_dataset(str(unet_file)) as full_ds:
        input_ds = full_ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31")).load()

    input_path = os.path.join(
        tempfile.gettempdir(),
        f".tmp_ddim_{year}_{os.getpid()}_{uuid.uuid4().hex}.nc",
    )
    input_ds.to_netcdf(input_path)

    dm = DDIMDataModule(
        train_input={},
        train_target={},
        val_input=None,
        val_target=None,
        test_input={"precip": input_path, "temp": input_path},
        test_target={"precip": input_path, "temp": input_path},
        batch_size=1,
        num_workers=0,
        preprocessing=config_dict,
        elevation=elevation_nc,
        unet_elevation=elevation_tif,
    )
    dm.setup()
    return dm, input_ds, input_path


def run_bilinear(args, models, bc_root, bilinear_dir, ref_grid, mask):
    for model in models:
        for tas_path, pr_path, period, y0, y1 in collect_bc_pairs(
            bc_root, model, args.start_year, args.end_year
        ):
            t0 = time.perf_counter()

            tas_out = add_year_suffix(
                os.path.join(bilinear_dir, os.path.relpath(tas_path, bc_root)),
                y0,
                y1,
            )
            pr_out = add_year_suffix(
                os.path.join(bilinear_dir, os.path.relpath(pr_path, bc_root)),
                y0,
                y1,
            )

            if not os.path.exists(tas_out):
                print(f"[bilinear] tas {y0}-{y1}: {tas_out}")
                run_cdo_remap(ref_grid, tas_path, tas_out, y0, y1)
                apply_mask(tas_out, "tas", mask)

            if not os.path.exists(pr_out):
                print(f"[bilinear] pr {y0}-{y1}: {pr_out}")
                run_cdo_remap(ref_grid, pr_path, pr_out, y0, y1)
                apply_mask(pr_out, "pr", mask)

            print(f"[bilinear] done in {time.perf_counter() - t0:.1f}s")


def run_unet(args, models, bilinear_dir, unet_dir, lat, lon, mask, device):
    pr_params, tas_params = load_scaling()
    elevation_nc, elevation_tif = load_elevations()
    model_unet = load_unet(device)

    lat2d, lon2d = latlon_2d(lat, lon)
    batch_size = 16

    for model in models:
        for tas_path, pr_path, period, y0, y1 in collect_bilinear_pairs(
            bilinear_dir, model, args.start_year, args.end_year
        ):
            t0 = time.perf_counter()
            run_id = get_id(tas_path, "tas")

            rel_dir = os.path.dirname(os.path.relpath(tas_path, bilinear_dir))
            out_path = os.path.join(
                unet_dir,
                rel_dir,
                f"UNet_{period}_{y0}-{y1}_tas_{run_id}.nc",
            )

            if os.path.exists(out_path):
                print(f"[unet] exists: {out_path}")
                continue

            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            unet_dm, input_ds = build_unet_datamodule(
                pr_path, tas_path, y0, y1, elevation_tif
            )
            ds = unet_dm.test_dataset
            n = len(ds)
            if n == 0:
                close_datasets(input_ds)
                continue

            sample = ds[0]
            if len(sample) == 3:
                x0, _y0, _e0 = sample
            else:
                x0, _y0 = sample

            spatial_shape = x0.shape[1:]
            times = input_ds["temp"]["time"].values
            preds = np.empty((n, 2, *spatial_shape), dtype=np.float32)

            for start in tqdm(range(0, n, batch_size), desc=f"UNet {run_id}"):
                end = min(start + batch_size, n)
                batch = []

                for idx in range(start, end):
                    sample = ds[idx]
                    if len(sample) == 3:
                        x, _y, _e = sample
                    else:
                        x, _y = sample

                    x = x.clone().float()
                    x[0] = torch.from_numpy(norm_pr(x[0].cpu().numpy(), pr_params))
                    x[1] = torch.from_numpy(norm_tas(x[1].cpu().numpy(), tas_params))
                    batch.append(x)

                batch = torch.stack(batch).to(device)

                with torch.no_grad():
                    y = model_unet(batch).cpu().numpy()

                y_denorm = np.empty_like(y)
                y_denorm[:, 0] = denorm_pr(y[:, 0], pr_params)
                y_denorm[:, 1] = denorm_tas(y[:, 1], tas_params)
                preds[start:end] = y_denorm

            preds = np.transpose(preds, (0, 2, 3, 1))
            preds[:, :, :, 0] = np.clip(preds[:, :, :, 0], 0, None)
            preds[:, :, :, 0] = np.where(mask[None, :, :], np.nan, preds[:, :, :, 0])
            preds[:, :, :, 1] = np.where(mask[None, :, :], np.nan, preds[:, :, :, 1])

            coords = {"time": times}
            if lat2d is not None:
                coords["lat"] = (("N", "E"), lat2d)
                coords["lon"] = (("N", "E"), lon2d)

            out_ds = xr.Dataset(
                {
                    "precip": (("time", "N", "E"), preds[:, :, :, 0]),
                    "temp": (("time", "N", "E"), preds[:, :, :, 1]),
                },
                coords=coords,
            )

            out_ds.to_netcdf(out_path)
            out_ds.close()
            close_datasets(input_ds)

            print(f"[unet] saved {out_path} in {time.perf_counter() - t0:.1f}s")


def run_ddim(args, models, unet_dir, ddim_dir, lat, lon, mask, device):
    pr_params, tas_params = load_scaling()
    elevation_nc, elevation_tif = load_elevations()
    ddim, sampler = load_ddim(device)

    lat2d, lon2d = latlon_2d(lat, lon)
    batch_size = 13
    target_years = set(range(args.start_year, args.end_year + 1))


    for model in models:
        search_pattern = os.path.join(unet_dir, model, "**", "UNet_*.nc")
        print(f"[ddim] glob pattern: {search_pattern}")

        all_unet_files = glob.glob(search_pattern, recursive=True)
        print(f"[ddim] found {len(all_unet_files)} UNet files for model {model}")
        for f in all_unet_files[:3]:
            print(f"  -> {f}")

        if not all_unet_files:
            print(f"[ddim] No UNet files found for model {model} under {unet_dir}")
            continue

        for unet_file in all_unet_files:
            fname = os.path.basename(unet_file)
            try:
                parts = fname.split("_")
                file_period_str = next(
                    p for p in parts if len(p) == 9 and p[4] == "-" and p[:4].isdigit()
                )
                file_y0, file_y1 = int(file_period_str[:4]), int(file_period_str[5:])
            except (StopIteration, ValueError):
                print(f"[ddim] Could not parse year range from {fname}, skipping")
                continue

            file_years = set(range(file_y0, file_y1 + 1))
            years_to_process = sorted(target_years & file_years)

            print(
                f"[ddim] {fname}: file_years={file_y0}-{file_y1}, years_to_process={years_to_process}"
            )

            if not years_to_process:
                continue

            for year in years_to_process:
                period = "historical" if year <= 2014 else "ssp370"
                t0 = time.perf_counter()

                rel_dir = os.path.dirname(os.path.relpath(unet_file, unet_dir))
                out_path = os.path.join(
                    ddim_dir,
                    rel_dir,
                    f"DDIM_{NUM_SAMPLES}samples_{period}_{year}-{year}_{fname}",
                )

                print(f"[ddim] out_path: {out_path}")

                if os.path.exists(out_path):
                    print(f"[ddim] exists: {out_path}")
                    continue

                os.makedirs(os.path.dirname(out_path), exist_ok=True)

                ddim_dm, input_ds, tmp_input = build_ddim_datamodule(
                    unet_file, year, elevation_nc, elevation_tif
                )
                ds = ddim_dm.test_dataset

                times = input_ds["time"].values
                n = len(ds)

                if DEBUG:
                    n=min(n,1)
                    times = times[:n]

                print(f"[ddim] year={year}, len(ds)={n}, len(times)={len(times)}")
                
                
                if n == 0:
                    print(f"[ddim] No data for year {year} in {unet_file}")
                    print(f"[ddim] Available times: {times[:5]} ...")
                    close_datasets({"input": input_ds})
                    os.remove(tmp_input)
                    continue

                if n != len(times):
                    close_datasets({"input": input_ds})
                    os.remove(tmp_input)
                    raise ValueError(f"len(ds)={n} != len(times)={len(times)}")

                sample = ds[0]
                if len(sample) != 3:
                    raise ValueError("Expected DDIM dataset to return (x, y, elev).")

                spatial_shape = tuple(sample[0].shape[1:])
                preds = np.empty((n, NUM_SAMPLES, 2, *spatial_shape), dtype=np.float32)

                for start in tqdm(range(0, n, batch_size), desc=f"DDIM {year} {fname}"):
                    end = min(start + batch_size, n)
                    batch, elev_batch = [], []

                    for idx in range(start, end):
                        x, _y, elev = ds[idx]
                        x = x.clone().float()
                        x[0] = torch.from_numpy(norm_pr(x[0].cpu().numpy(), pr_params))
                        x[1] = torch.from_numpy(norm_tas(x[1].cpu().numpy(), tas_params))
                        batch.append(x)
                        elev = torch.as_tensor(elev, dtype=torch.float32)
                        if elev.ndim == 2:
                            elev = elev.unsqueeze(0)
                        elev_batch.append(elev)

                    batch = torch.stack(batch).to(device)
                    elev_batch = torch.stack(elev_batch).to(device)
                    if elev_batch.ndim != 4 or elev_batch.shape[1] != 1:
                        raise ValueError(
                            f"Expected elevation [B,1,H,W], got {tuple(elev_batch.shape)}"
                        )

                    with torch.no_grad():
                        unet_pred = ddim.unet_regr(batch)
                        context = [(unet_pred, None), (elev_batch, None)]
                        sample_shape = tuple(unet_pred.shape[1:])
                        if sample_shape != (2, *spatial_shape):
                            raise ValueError(f"Unexpected UNet output shape {sample_shape}")

                        ema_scope = getattr(ddim, "ema_scope", None)
                        scope = ema_scope() if callable(ema_scope) else nullcontext()
                        with scope:
                            for s in range(NUM_SAMPLES):
                                gen = torch.Generator(device=device).manual_seed(SEED + start * NUM_SAMPLES + s)
                                z = torch.randn((end - start, *sample_shape), device=device, generator=gen)
                                residual, _ = sampler.sample(
                                    S=DDIM_STEPS,
                                    batch_size=end - start,
                                    shape=sample_shape,
                                    conditioning=context,
                                    eta=ETA,
                                    verbose=False,
                                    x_T=z,
                                    schedule="cosine",
                                )

                                y = (unet_pred + residual).cpu().numpy()
                                preds[start:end, s, 0] = denorm_pr(y[:, 0], pr_params)
                                preds[start:end, s, 1] = denorm_tas(y[:, 1], tas_params)

                preds = np.transpose(preds, (0, 1, 3, 4, 2))
                preds[..., 0] = np.clip(preds[..., 0], 0, None)
                preds[..., 0] = np.where(mask[None, None, :, :], np.nan, preds[..., 0])
                preds[..., 1] = np.where(mask[None, None, :, :], np.nan, preds[..., 1])

                coords = {
                    "time": times,
                    "sample": np.arange(NUM_SAMPLES),
                }
                if lat2d is not None:
                    coords["lat"] = (("N", "E"), lat2d)
                    coords["lon"] = (("N", "E"), lon2d)

                out_ds = xr.Dataset(
                    {
                        "precip": (("time", "sample", "N", "E"), preds[..., 0]),
                        "temp": (("time", "sample", "N", "E"), preds[..., 1]),
                    },
                    coords=coords,
                )
                out_ds.to_netcdf(out_path)
                out_ds.close()
                close_datasets({"input": input_ds})
                os.remove(tmp_input)

                print(f"[ddim] saved {out_path} in {time.perf_counter() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_year", type=int, required=True)
    parser.add_argument("--end_year", type=int, required=True)
    parser.add_argument("--mode", choices=["bilinear", "unet", "ddim"], required=True)
    parser.add_argument("--ensemble", choices=["EQM_C", "dOTC", "CDF-t"], required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref_grid, lat, lon, mask = load_grid()

    bc_root = f"{config.BIAS_CORRECTED_DIR_SSP370}/{args.ensemble}"
    out_root = os.path.join(os.path.dirname(config.BIAS_CORRECTED_DIR_SSP370), "BC_SR")

    bilinear_dir = os.path.join(out_root, "Bilinear", args.ensemble)
    unet_dir = os.path.join(out_root, "Bilinear_UNet", args.ensemble)
    ddim_dir = os.path.join(out_root, "Bilinear_UNet_DDIM", args.ensemble)

    models = sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(bc_root, "*"))
        if os.path.isdir(p)
    )

    if args.mode == "bilinear":
        run_bilinear(args, models, bc_root, bilinear_dir, ref_grid, mask)
    elif args.mode == "unet":
        run_unet(args, models, bilinear_dir, unet_dir, lat, lon, mask, device)
    elif args.mode == "ddim":
        run_ddim(args, models, unet_dir, ddim_dir, lat, lon, mask, device)

    print(
        f"[done] {args.mode} {args.ensemble} {args.start_year}-{args.end_year} in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()