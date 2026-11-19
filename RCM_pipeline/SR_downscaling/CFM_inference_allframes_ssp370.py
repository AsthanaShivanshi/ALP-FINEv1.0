import argparse
import glob
import json
import os
import sys
import tempfile
import time
import uuid
import warnings
from contextlib import nullcontext

import config
import hydra
import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf
from torchdiffeq import odeint
from tqdm import tqdm

sys.path.append(config.DM_DIR)
sys.path.append(config.LDM_PROJ_PATH)
sys.path.append(config.FM_PROJ_PATH)

warnings.filterwarnings("ignore")

from UNet.DownscalingDataModule import (
    DownscalingDataModule as UNetDataModule,
)
from CFM_conditional.DownscalingDataModule import (
    DownscalingDataModule as FMDataModule,
)
from CFM_conditional.models.components.unet import DownscalingUnet
from CFM_conditional.models.diff_module import FMContextual

NUM_SAMPLES = 10
SEED = 42

DEBUG = False

UNET_CKPT = f"{config.LDM_PROJ_PATH}/trained_ckpts/BILINEAR_32_lr0.001_factor0.5_pat3.ckpt"
FM_CKPT = f"{config.FM_PROJ_PATH}/trained_ckpts/BILINEAR_CFM_L2_noise_to_target.ckpt"
FM_CFG = f"{config.FM_PROJ_PATH}/configs/FM_bivariate_config_bilinear.yaml"
ELEVATION_NC = f"{config.FM_PROJ_PATH}/elevation.nc"
ELEVATION_TIF = f"{config.FM_PROJ_PATH}/elevation.tif"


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


def load_models(cfg, device):
    u = cfg.model.unet_regr
    unet = DownscalingUnet(in_ch=u.in_ch, out_ch=u.out_ch, features=list(u.features))
    sd = torch.load(UNET_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    sd = {(k[len("unet."):] if k.startswith("unet.") else k): v for k, v in sd.items()}
    unet.load_state_dict(sd, strict=True)

    m = cfg.model
    fm = FMContextual(
        denoiser=hydra.utils.instantiate(m.denoiser),
        context_encoder=hydra.utils.instantiate(cfg.conditioner),
        unet_regr=unet,
        lr=m.lr,
        loss_type=m.loss_type,
        use_ema=m.use_ema,
        ema_decay=m.ema_decay,
        fm_type=m.fm_type,
        fm_sigma=m.fm_sigma,
        source_init=m.source_init,
        source_noise_std=m.source_noise_std,
    )
    ckpt = torch.load(FM_CKPT, map_location="cpu", weights_only=False)
    fm.load_state_dict(ckpt["state_dict"], strict=True)
    return fm.to(device).eval()


@torch.no_grad()
def sample_field(fm, context, x0, steps, solver):
    def ode_fn(t, xt):
        t_batch = t.expand(xt.shape[0]).view(-1, 1, 1, 1)
        return fm.denoiser(xt, t_batch, context=context)

    t_span = torch.linspace(0.0, 1.0, steps + 1, device=x0.device, dtype=x0.dtype)
    return odeint(ode_fn, x0, t_span, method=solver)[-1]


def build_datamodules(unet_file, year):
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
        f".tmp_cfm_{year}_{os.getpid()}_{uuid.uuid4().hex}.nc",
    )
    input_ds.to_netcdf(input_path)

    kwargs = dict(
        train_input={},
        train_target={},
        val_input=None,
        val_target=None,
        test_input={"precip": input_path, "temp": input_path},
        test_target={"precip": input_path, "temp": input_path},
        batch_size=1,
        num_workers=0,
        preprocessing=config_dict,
    )
    unet_dm = UNetDataModule(**kwargs, elevation=ELEVATION_TIF)
    fm_dm = FMDataModule(**kwargs, elevation=ELEVATION_NC, unet_elevation=ELEVATION_TIF)
    unet_dm.setup()
    fm_dm.setup()
    return unet_dm, fm_dm, input_ds, input_path


def normalize_input(x, pr_params, tas_params):
    x = x.clone().float()
    x[0] = torch.from_numpy(norm_pr(x[0].cpu().numpy(), pr_params))
    x[1] = torch.from_numpy(norm_tas(x[1].cpu().numpy(), tas_params))
    return x


def run_cfm(args, cfg, models, unet_dir, cfm_dir, lat, lon, mask, device):
    pr_params, tas_params = load_scaling()
    fm = load_models(cfg, device)
    noise_std = cfg.model.source_noise_std

    lat2d, lon2d = latlon_2d(lat, lon)
    batch_size = 16
    target_years = set(range(args.start_year, args.end_year + 1))

    for model in models:
        all_unet_files = glob.glob(
            os.path.join(unet_dir, model, "**", "UNet_*.nc"), recursive=True
        )
        print(f"[cfm] found {len(all_unet_files)} UNet files for model {model}")

        for unet_file in all_unet_files:
            fname = os.path.basename(unet_file)
            try:
                parts = fname.split("_")
                file_period_str = next(
                    p for p in parts if len(p) == 9 and p[4] == "-" and p[:4].isdigit()
                )
                file_y0, file_y1 = int(file_period_str[:4]), int(file_period_str[5:])
            except (StopIteration, ValueError):
                print(f"[cfm] Could not parse year range from {fname}, skipping")
                continue

            years_to_process = sorted(target_years & set(range(file_y0, file_y1 + 1)))

            for year in years_to_process:
                period = "historical" if year <= 2014 else "ssp370"
                t0 = time.perf_counter()

                rel_dir = os.path.dirname(os.path.relpath(unet_file, unet_dir))
                out_path = os.path.join(
                    cfm_dir,
                    rel_dir,
                    f"CFM_{NUM_SAMPLES}samples_{period}_{year}-{year}_{fname}",
                )
                if os.path.exists(out_path):
                    print(f"[cfm] exists: {out_path}")
                    continue
                os.makedirs(os.path.dirname(out_path), exist_ok=True)

                unet_dm, fm_dm, input_ds, tmp_input = build_datamodules(unet_file, year)
                unet_ds = unet_dm.test_dataset
                fm_ds = fm_dm.test_dataset

                times = input_ds["time"].values
                n = len(fm_ds)

                if DEBUG:
                    n = min(n, 1)
                    times = times[:n]

                print(
                    f"[cfm] year={year}, len(fm_ds)={n}, len(unet_ds)={len(unet_ds)}, len(times)={len(times)}"
                )

                if n == 0:
                    print(f"[cfm] No data for year {year} in {unet_file}")
                    input_ds.close()
                    os.remove(tmp_input)
                    continue

                if n != len(times) or (not DEBUG and len(unet_ds) != n):
                    input_ds.close()
                    os.remove(tmp_input)
                    raise ValueError(
                        f"len(fm_ds)={n}, len(unet_ds)={len(unet_ds)}, len(times)={len(times)} mismatch"
                    )

                spatial_shape = tuple(unet_ds[0][0].shape[1:])
                preds = np.empty((n, NUM_SAMPLES, 2, *spatial_shape), dtype=np.float32)

                for start in tqdm(range(0, n, batch_size), desc=f"CFM {year} {fname}"):
                    end = min(start + batch_size, n)
                    unet_batch, elev_batch = [], []

                    for idx in range(start, end):
                        unet_x = unet_ds[idx][0]
                        unet_batch.append(normalize_input(unet_x, pr_params, tas_params))
                        elev = torch.as_tensor(fm_ds[idx][2], dtype=torch.float32)
                        if elev.ndim == 2:
                            elev = elev.unsqueeze(0)
                        elev_batch.append(elev)

                    unet_batch = torch.stack(unet_batch).to(device)
                    elev_batch = torch.stack(elev_batch).to(device)
                    if elev_batch.ndim != 4 or elev_batch.shape[1] != 1:
                        raise ValueError(
                            f"Expected elevation [B,1,H,W], got {tuple(elev_batch.shape)}"
                        )

                    with torch.no_grad():
                        unet_pred = fm.unet_regr(unet_batch)
                        shape = unet_pred.shape
                        if tuple(shape[1:]) != (2, *spatial_shape):
                            raise ValueError(f"Unexpected UNet output shape {tuple(shape[1:])}")

                        scope = fm.ema_scope() if cfg.model.use_ema else nullcontext()
                        with scope:
                            context = fm.context_encoder(fm.make_cond(unet_pred, elev_batch))
                            for s in range(NUM_SAMPLES):
                                torch.manual_seed(SEED + s)
                                np.random.seed(SEED + s)

                                z = noise_std * torch.randn(shape, device=device)
                                sample = sample_field(
                                    fm, context, z, args.num_steps, args.solver
                                )

                                y = sample.cpu().numpy()
                                preds[start:end, s, 0] = denorm_pr(y[:, 0], pr_params)
                                preds[start:end, s, 1] = denorm_tas(y[:, 1], tas_params)

                preds[:, :, 0] = np.clip(preds[:, :, 0], 0, None)
                preds[:, :, 0] = np.where(mask[None, None], np.nan, preds[:, :, 0])
                preds[:, :, 1] = np.where(mask[None, None], np.nan, preds[:, :, 1])

                coords = {"time": times, "sample": np.arange(NUM_SAMPLES)}
                if lat2d is not None:
                    coords["lat"] = (("N", "E"), lat2d)
                    coords["lon"] = (("N", "E"), lon2d)

                out_ds = xr.Dataset(
                    {
                        "precip": (("time", "sample", "N", "E"), preds[:, :, 0]),
                        "temp": (("time", "sample", "N", "E"), preds[:, :, 1]),
                    },
                    coords=coords,
                )
                out_ds.to_netcdf(out_path)
                out_ds.close()
                input_ds.close()
                os.remove(tmp_input)

                print(f"[cfm] saved {out_path} in {time.perf_counter() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_year", type=int, required=True)
    parser.add_argument("--end_year", type=int, required=True)
    parser.add_argument("--ensemble", choices=["EQM_C", "dOTC", "CDF-t"], required=True)
    parser.add_argument("--solver", type=str, default="rk4")
    parser.add_argument("--num_steps", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(FM_CFG)
    _, lat, lon, mask = load_grid()

    bc_root = f"{config.BIAS_CORRECTED_DIR_SSP370}/{args.ensemble}"
    out_root = os.path.join(os.path.dirname(config.BIAS_CORRECTED_DIR_SSP370), "BC_SR")
    unet_dir = os.path.join(out_root, "Bilinear_UNet", args.ensemble)
    cfm_dir = os.path.join(out_root, "Bilinear_UNet_CFM", args.ensemble)

    models = sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(bc_root, "*"))
        if os.path.isdir(p)
    )

    run_cfm(args, cfg, models, unet_dir, cfm_dir, lat, lon, mask, device)

if __name__ == "__main__":
    main()