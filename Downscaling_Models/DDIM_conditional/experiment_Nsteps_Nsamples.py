import argparse
import gc
import json
import os
import pathlib
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import properscoring as ps
import torch
import xarray as xr
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity as sk_ssim
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

_cfg_path = pathlib.Path(__file__).parent / "configs/paths/paths_12km_bivariate_bilinear.yaml"
_paths = OmegaConf.load(_cfg_path)

from UNet.models.unet_module import DownscalingUnetLightning
from UNet.DownscalingDataModule import (
    DownscalingDataModule as UNetDataModule,
)
from DDIM_conditional.models.unet_module import (
    DownscalingUnetLightning as DDIMTrainingUNet,
)
from DDIM_conditional.DownscalingDataModule import (
    DownscalingDataModule as DDIMDataModule,
)
from DDIM_conditional.models.components.diff.denoiser.unet import (
    UNetModel,
)
from DDIM_conditional.models.components.diff.denoiser.ddim import (
    DDIMSampler,
)
from DDIM_conditional.models.components.diff.conditioner import (
    AFNOConditionerNetCascade,
)
from DDIM_conditional.models.diff_module import (
    DDIMResidualContextual,
)

eta = 0.0
base_seed = 42
DEFAULT_YEAR = 2012
PRECIP_MIN_MEAN = 0.05

UNET_CHECKPOINT = Path(_paths.inference.unet_checkpoint)
DDIM_CHECKPOINT = Path(_paths.inference.ddim_checkpoint)
OUTPUT_DIR      = Path(_paths.inference.output_dir) / "Valset_Experiments"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def denormalize(fields, pr_params, temp_params):
    out = np.empty_like(fields, dtype=np.float32)
    out[..., 0, :, :] = (
        np.exp(fields[..., 0, :, :] * pr_params["std"] + pr_params["mean"])
        - pr_params["epsilon"]
    )
    out[..., 1, :, :] = fields[..., 1, :, :] * temp_params["std"] + temp_params["mean"]
    return out


def fit_mask(mask, shape):
    h, w = shape
    if mask.ndim != 2 or mask.shape[0] < h or mask.shape[1] < w:
        raise ValueError(f"Cannot fit mask {mask.shape} to target {shape}.")
    r = (mask.shape[0] - h) // 2
    c = (mask.shape[1] - w) // 2
    return mask[r:r + h, c:c + w]


# ----------------------------- metrics (same as FM / cobweb) -----------
def _mean(x):
    a = np.asarray(list(x), dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else np.nan


def _valid_precip_times(obs):
    """obs: (T,H,W). Frames whose domain-mean precip >= PRECIP_MIN_MEAN."""
    out = []
    for t in range(obs.shape[0]):
        f = obs[t]
        fin = np.isfinite(f)
        if fin.sum() > 0 and np.nanmean(f[fin]) >= PRECIP_MIN_MEAN:
            out.append(t)
    return out


def _ssim_2d(obs2d, pred2d):
    valid = np.isfinite(obs2d) & np.isfinite(pred2d)
    if not np.any(valid):
        return np.nan
    o = np.where(valid, obs2d, np.nanmean(obs2d[valid]))
    p = np.where(valid, pred2d, np.nanmean(pred2d[valid]))
    dr = o[valid].max() - o[valid].min()
    if dr == 0:
        return 1.0 if np.allclose(o, p, equal_nan=True) else 0.0
    try:
        return float(sk_ssim(o, p, data_range=dr))
    except Exception:
        return np.nan


def ssim_score(obs, pred, is_precip=False):
    """obs: (T,H,W); pred: (S,T,H,W) or (T,H,W)."""
    if pred.ndim == 3:
        pred = pred[None]
    times = _valid_precip_times(obs) if is_precip else range(obs.shape[0])
    vals = [
        _ssim_2d(obs[t], pred[s, t])
        for t in times
        for s in range(pred.shape[0])
    ]
    return _mean(vals)


def crps_score(obs, pred):
    """obs: (T,H,W); pred: (S,T,H,W) or (T,H,W) (deterministic -> 1 member -> MAE)."""
    if pred.ndim == 3:
        pred = pred[None]
    vals = []
    for t in range(obs.shape[0]):
        o = obs[t]
        ens = pred[:, t]
        valid = np.isfinite(o) & np.all(np.isfinite(ens), axis=0)
        vals.append(
            float(np.mean(ps.crps_ensemble(o[valid], ens[:, valid].T)))
            if np.any(valid) else np.nan
        )
    return _mean(vals)


def get_ddim_frame(dataset, idx):
    sample = dataset[idx]
    if len(sample) == 3:
        inputs, target, elevation = sample
    elif len(sample) == 2:
        inputs, target = sample
        if inputs.ndim != 3 or inputs.shape[0] != 3:
            raise ValueError("DDIM dataset did not supply an elevation channel.")
        elevation = inputs[2:3]
    else:
        raise ValueError("Expected DDIM dataset to return (x, y) or (x, y, elev).")

    elevation = torch.as_tensor(elevation, dtype=torch.float32)
    if elevation.ndim == 2:
        elevation = elevation.unsqueeze(0)
    if elevation.ndim != 3 or elevation.shape[0] != 1:
        raise ValueError(f"Expected elevation [1,H,W], got {elevation.shape}.")
    return inputs, target, elevation


def prepare_data(year):
    elev_tif = Path(_paths.data.static.unet_elevation)
    elev_nc  = Path(_paths.data.static.elevation)

    input_paths = {
        "precip": _paths.data.val.input.precip,
        "temp":   _paths.data.val.input.temp,
    }
    target_paths = {
        "precip": _paths.data.val.target.precip,
        "temp":   _paths.data.val.target.temp,
    }

    dataset_cfg = {
        "variables": {
            "input": {"precip": "RhiresD", "temp": "TabsD"},
            "target": {"precip": "RhiresD", "temp": "TabsD"},
        },
        "preprocessing": {"nan_to_num": True, "nan_value": 0.0},
    }

    common_kwargs = {
        "train_input": {},
        "train_target": {},
        "val_input": None,
        "val_target": None,
        "test_input": input_paths,
        "test_target": target_paths,
        "batch_size": 1,
        "num_workers": 0,
        "preprocessing": dataset_cfg,
    }

    unet_dm = UNetDataModule(**common_kwargs, elevation=str(elev_tif))
    ddim_dm = DDIMDataModule(
        **common_kwargs,
        elevation=str(elev_nc),
        unet_elevation=str(elev_tif),
    )
    unet_dm.setup()
    ddim_dm.setup()

    with open(_paths.inference.pr_params) as f:
        pr_params = json.load(f)
    with open(_paths.inference.temp_params) as f:
        temp_params = json.load(f)

    with xr.open_dataset(_paths.inference.swiss_mask) as ds:
        swiss = ds["TabsD"].values
        if swiss.ndim == 3:
            swiss = swiss[0]
        swiss_mask = np.isfinite(swiss) & (swiss > 0)
        y_dim, x_dim = ds["TabsD"].dims[-2], ds["TabsD"].dims[-1]
        ys, xs = ds[y_dim].values, ds[x_dim].values

    with xr.open_dataset(target_paths["precip"]) as ds:
        times = ds["time"].load().values
    year_mask = (times >= np.datetime64(f"{year}-01-01")) & (
        times < np.datetime64(f"{year + 1}-01-01")
    )
    indices = np.where(year_mask)[0]
    if len(indices) == 0:
        raise ValueError(f"No validation frames found for year {year}.")

    return {
        "ddim_dm": ddim_dm,
        "pr_params": pr_params,
        "temp_params": temp_params,
        "swiss_mask": swiss_mask,
        "ys": ys,
        "xs": xs,
        "y_dim": y_dim,
        "x_dim": x_dim,
        "times": times[indices],
        "indices": indices,
    }


def save_nc(path, arr, times, ys, xs, y_dim, x_dim):

    if arr.ndim == 4:
        arr = arr[:, None]
    dims = ("time", "sample", y_dim, x_dim)
    coords = {"time": times, "sample": np.arange(arr.shape[1]), y_dim: ys, x_dim: xs}
    ds = xr.Dataset(
        {
            "precip": (dims, arr[..., 0, :, :]),
            "temp": (dims, arr[..., 1, :, :]),
        },
        coords=coords,
    )
    ds.to_netcdf(path, encoding={v: {"_FillValue": np.nan} for v in ("precip", "temp")})
    print(f"Saved {path}")


def load_models():
    unet = DownscalingUnetLightning(
        in_ch=3,
        out_ch=2,
        features=[64, 128, 256, 512],
        channel_names=["precip", "temp"],
    )
    unet_ckpt = torch.load(UNET_CHECKPOINT, map_location="cpu", weights_only=False)
    unet.load_state_dict(unet_ckpt["state_dict"], strict=True)
    unet = unet.to(DEVICE).eval()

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

    training_unet = DDIMTrainingUNet.load_from_checkpoint(
        str(UNET_CHECKPOINT),
        map_location="cpu",
        strict=False,
    )
    training_unet.load_state_dict(unet_ckpt["state_dict"], strict=False)
    training_unet.eval()
    training_unet.requires_grad_(False)

    ddim = DDIMResidualContextual(
        denoiser=denoiser,
        context_encoder=conditioner,
        unet_regr=training_unet.unet,
        sampler_cfg={
            "schedule": "cosine",
            "device": str(DEVICE),
            "ddim_num_steps": 30,
            "ddim_eta": 0.0,
        },
        timesteps=1000,
        parameterization="v",
        loss_type="l1",
        beta_schedule="cosine",
        linear_start=1e-4,
        linear_end=1e-2,
        cosine_s=8e-3,
        use_ema=True,
        ema_decay=0.9999,
        lr=1e-4,
    )

    ddim_ckpt = torch.load(DDIM_CHECKPOINT, map_location="cpu", weights_only=False)
    ddim.load_state_dict(ddim_ckpt["state_dict"], strict=True)
    ddim = ddim.to(DEVICE).eval()

    return unet, ddim, DDIMSampler(ddim, device=DEVICE)


@torch.no_grad()
def run_experiment(S, num_samples, year, data, ddim, sampler):
    ddim_dm = data["ddim_dm"]
    pr_params, temp_params = data["pr_params"], data["temp_params"]
    indices, times = data["indices"], data["times"]
    N = len(indices)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"year{year}_steps{S}_samples{num_samples}_eta{eta}"
    unet_nc = OUTPUT_DIR / f"unet_downscaled_val_set_year_{year}.nc"
    ddim_nc = OUTPUT_DIR / f"ddim_samples_{tag}.nc"
    metrics_csv = OUTPUT_DIR / f"ddim_inference_experiment_results_{tag}.csv"

    first_target = get_ddim_frame(ddim_dm.test_dataset, int(indices[0]))[1]
    h, w = first_target.shape[-2:]
    swiss_mask = fit_mask(data["swiss_mask"], (h, w))

    unet_all = np.empty((N, 2, h, w), dtype=np.float32)
    ddim_all = np.empty((N, num_samples, 2, h, w), dtype=np.float32)
    target_all = np.empty((N, 2, h, w), dtype=np.float32)

    t0 = time.time()
    for k, idx in enumerate(tqdm(indices, desc=f"steps={S} samples={num_samples}")):
        idx = int(idx)
        ddim_inputs, frame_target, elevation = get_ddim_frame(ddim_dm.test_dataset, idx)

        unet_pred = ddim.unet_regr(ddim_inputs.unsqueeze(0).to(DEVICE))
        unet_all[k] = unet_pred[0].cpu().numpy()
        target_all[k] = frame_target[:2].cpu().numpy()

        elevation = elevation.unsqueeze(0).to(DEVICE)
        context = [(unet_pred, None), (elevation, None)]
        sample_shape = tuple(unet_pred.shape[1:])

        for j in range(num_samples):
            seed_j = base_seed + j
            torch.manual_seed(seed_j)
            np.random.seed(seed_j)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_j)

            z = torch.randn((1, *sample_shape), device=DEVICE)
            residual, _ = sampler.sample(
                S=S,
                batch_size=1,
                shape=sample_shape,
                conditioning=context,
                eta=eta,
                verbose=False,
                x_T=z,
                schedule="cosine",
            )
            ddim_all[k, j] = (unet_pred + residual)[0].cpu().numpy()

    elapsed = time.time() - t0

    ddim_phys = denormalize(ddim_all, pr_params, temp_params)
    unet_phys = denormalize(unet_all, pr_params, temp_params)
    target_phys = denormalize(target_all, pr_params, temp_params)

    for arr in (ddim_phys, unet_phys):
        arr[..., 0, :, :] = np.maximum(arr[..., 0, :, :], 0)

    for arr in (ddim_phys, unet_phys, target_phys):
        arr[..., :, :, :] = np.where(swiss_mask, arr, np.nan)

    if not unet_nc.exists():
        save_nc(unet_nc, unet_phys, times, data["ys"], data["xs"], data["y_dim"], data["x_dim"])
    save_nc(ddim_nc, ddim_phys, times, data["ys"], data["xs"], data["y_dim"], data["x_dim"])

    pred_temp = np.moveaxis(ddim_phys[:, :, 1], 1, 0)    # (S,T,H,W)
    pred_precip = np.moveaxis(ddim_phys[:, :, 0], 1, 0)
    ref_temp, ref_precip = target_phys[:, 1], target_phys[:, 0]

    row = {
        "num_steps": S,
        "num_samples": num_samples,
        "inference_time_mins": elapsed / 60.0,
        "nc_file": str(ddim_nc),
        "SSIM_temp_DDIM": ssim_score(ref_temp, pred_temp),
        "SSIM_precip_DDIM": ssim_score(ref_precip, pred_precip, is_precip=True),
        "CRPS_temp_DDIM": crps_score(ref_temp, pred_temp),
        "CRPS_precip_DDIM": crps_score(ref_precip, pred_precip),
        "SSIM_temp_UNet": ssim_score(ref_temp, unet_phys[:, 1]),
        "SSIM_precip_UNet": ssim_score(ref_precip, unet_phys[:, 0], is_precip=True),
        "CRPS_temp_UNet": crps_score(ref_temp, unet_phys[:, 1]),
        "CRPS_precip_UNet": crps_score(ref_precip, unet_phys[:, 0]),
    }

    pd.DataFrame([row]).to_csv(metrics_csv, index=False)
    print(f"Metrics saved to {metrics_csv}")
    print(f"[Timing] DDIM inference: {elapsed:.2f} s ({elapsed / 60:.2f} min)")

    del ddim_all, ddim_phys, unet_all, unet_phys, target_all, target_phys
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--S", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    args = parser.parse_args()

    if args.S is not None and args.num_samples is not None:
        denoising_steps_list = [args.S]
        num_samples_list = [args.num_samples]
    else:
        denoising_steps_list = [10, 20, 25, 30, 35, 50, 75, 100]
        num_samples_list = [2, 4, 6, 8, 10, 15]

    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)
    print(f"Using random seed: {base_seed}")

    data = prepare_data(args.year)
    _, ddim, sampler = load_models()
    print("Inference ready")

    for S in tqdm(denoising_steps_list, desc="steps"):
        if S < 1 or S >= 1000:
            raise ValueError("S must be between 1 and 999.")
        for num_samples in tqdm(num_samples_list, desc="samples", leave=False):
            run_experiment(S, num_samples, args.year, data, ddim, sampler)


if __name__ == "__main__":
    main()