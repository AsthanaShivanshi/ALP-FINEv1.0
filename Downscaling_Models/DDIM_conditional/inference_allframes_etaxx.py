import argparse
import gc
import json
import os
import pathlib
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf
from tqdm import tqdm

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

from DDIM_conditional.models.components.diff.denoiser.unet import UNetModel
from DDIM_conditional.models.components.diff.denoiser.ddim import DDIMSampler
from DDIM_conditional.models.components.diff.conditioner import (
    AFNOConditionerNetCascade,
)
from DDIM_conditional.models.diff_module import DDIMResidualContextual


UNET_CHECKPOINT = Path(_paths.inference.unet_checkpoint)
DDIM_CHECKPOINT = Path(_paths.inference.ddim_checkpoint)
OUTPUT_DIR      = Path(_paths.inference.output_dir)

CHANNEL_NAMES = ("Precip", "Temp")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def denormalize(fields, pr_params, temp_params):
    result = np.empty_like(fields, dtype=np.float32)
    result[0] = (
        np.exp(fields[0] * pr_params["std"] + pr_params["mean"])
        - pr_params["epsilon"]
    )
    result[1] = fields[1] * temp_params["std"] + temp_params["mean"]
    return result


def fit_mask(mask, shape):
    height, width = shape
    row = (mask.shape[0] - height) // 2
    col = (mask.shape[1] - width) // 2
    return mask[row:row + height, col:col + width]


def prepare_data():
    elev_tif = Path(_paths.data.static.unet_elevation)
    elev_nc  = Path(_paths.data.static.elevation)

    input_paths = {
        "precip": _paths.data.test.input.precip,
        "temp":   _paths.data.test.input.temp,
    }
    target_paths = {
        "precip": _paths.data.test.target.precip,
        "temp":   _paths.data.test.target.temp,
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

    unet_dm = UNetDataModule(
        **common_kwargs,
        elevation=str(elev_tif),
    )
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

    with xr.open_dataset(_paths.data.test.target.precip) as ds:
        precip_mask = np.isfinite(ds["RhiresD"].isel(time=0).values)

    with xr.open_dataset(_paths.inference.swiss_mask) as ds:
        swiss = ds["TabsD"].values
        if swiss.ndim == 3:
            swiss = swiss[0]
        swiss_mask = np.isfinite(swiss) & (swiss > 0)

    with xr.open_dataset(target_paths["precip"]) as ds:
        times = ds["time"].load().values

    return (
        unet_dm,
        ddim_dm,
        times,
        pr_params,
        temp_params,
        precip_mask,
        swiss_mask,
    )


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
        raise ValueError("Expected DDIM dataset to return (x,y) or (x,y,elev).")

    elevation = torch.as_tensor(elevation, dtype=torch.float32)
    if elevation.ndim == 2:
        elevation = elevation.unsqueeze(0)
    if elevation.ndim != 3 or elevation.shape[0] != 1:
        raise ValueError(f"Expected elevation [1,H,W], got {elevation.shape}.")
    return inputs, target, elevation


def load_models():
    unet = DownscalingUnetLightning(
        in_ch=3,
        out_ch=2,
        features=[64, 128, 256, 512],
        channel_names=["precip", "temp"],
    )
    checkpoint = torch.load(
        UNET_CHECKPOINT, map_location="cpu", weights_only=False
    )
    unet.load_state_dict(checkpoint["state_dict"], strict=True)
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
    incompatible = training_unet.load_state_dict(
        checkpoint["state_dict"],
        strict=False,
    )
    missing = [key for key in incompatible.missing_keys if key != "loss_weights"]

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
        loss_type="l2",
        beta_schedule="cosine",
        linear_start=1e-4,
        linear_end=1e-2,
        cosine_s=8e-3,
        use_ema=True,
        ema_decay=0.9999,
        lr=1e-4,
    )

    checkpoint = torch.load(
        DDIM_CHECKPOINT, map_location="cpu", weights_only=False
    )
    ddim.load_state_dict(checkpoint["state_dict"], strict=True)
    ddim = ddim.to(DEVICE).eval()

    return unet, ddim, DDIMSampler(ddim, device=DEVICE)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--S", type=int, default=30)
    parser.add_argument("--num_samples", type=int, default=10)
    args = parser.parse_args()

    S = args.S
    num_samples = args.num_samples
    eta = 0.0
    base_seed = 42

    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    if S < 1 or S >= 1000:
        parser.error("S must be between 1 and 999.")

    data = prepare_data()
    models = load_models()

    unet_dm, ddim_dm, times, pr_params, temp_params, precip_mask, swiss_mask = data
    _, ddim, sampler = models

    N = len(ddim_dm.test_dataset)

    with xr.open_dataset(_paths.inference.swiss_mask) as ds:
        swiss_da = ds["TabsD"].load()
        if swiss_da.ndim == 3:
            swiss_da = swiss_da.isel(time=0)
        y_dim, x_dim = swiss_da.dims[-2], swiss_da.dims[-1]
        y_coords = swiss_da.coords[y_dim].values
        x_coords = swiss_da.coords[x_dim].values

    unet_all = None
    ddim_all = None
    spatial_shape = None

    gc.collect()

    for idx in range(N):
        unet_inputs, _ = unet_dm.test_dataset[idx]
        ddim_inputs, frame_target, elevation = get_ddim_frame(
            ddim_dm.test_dataset, idx
        )

        if idx == 0:
            target_np = frame_target[:2].cpu().numpy()
            spatial_shape = target_np.shape[-2:]
            unet_all = np.empty((N, 2, *spatial_shape), dtype=np.float32)
            ddim_all = np.empty((N, num_samples, 2, *spatial_shape), dtype=np.float32)

        unet_pred = ddim.unet_regr(ddim_inputs.unsqueeze(0).to(DEVICE))
        unet_all[idx] = unet_pred[0].cpu().numpy()

        elevation = elevation.unsqueeze(0).to(DEVICE)
        context = [(unet_pred, None), (elevation, None)]
        sample_shape = tuple(unet_pred.shape[1:])

        generator = torch.Generator(device=DEVICE).manual_seed(base_seed + idx)
        noise = torch.randn((1, *sample_shape), device=DEVICE, generator=generator)

        ema_scope = getattr(ddim, "ema_scope", None)

        if callable(ema_scope):
            scope_ctx = ema_scope()
        else:
            from contextlib import nullcontext
            scope_ctx = nullcontext()

        with scope_ctx:
            for j in range(num_samples):
                seed_j = base_seed + j
                torch.manual_seed(seed_j)
                np.random.seed(seed_j)

                z = torch.randn((1, *sample_shape), device=DEVICE)
                residual, _ = sampler.sample(
                    S=S,
                    batch_size=1,
                    shape=sample_shape,
                    conditioning=context,
                    eta=eta,
                    verbose=False,
                    x_T=z if j != 0 else noise.clone(),
                    schedule="cosine",
                )

                final_pred = unet_pred + residual
                final_pred_np = final_pred[0].cpu().numpy()

                ddim_pred_denorm = denormalize(final_pred_np, pr_params, temp_params)
                ddim_all[idx, j] = ddim_pred_denorm

        if (idx + 1) % 10 == 0 or idx == N - 1:
            print(f"Processed {idx + 1}/{N} frames")

    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    unet_nc_path = output_dir / "unet_downscaled_test_set_2015_2023.nc"
    ddim_nc_path = output_dir / f"L2_ddim_downscaled_test_set_S{S}_samples{num_samples}_eta{eta}.nc"

    swiss_mask_np = np.isfinite(swiss_da.values) & (swiss_da.values > 0)

    unet_all_denorm = np.empty_like(unet_all, dtype=np.float32)
    unet_all_denorm[:, 0] = np.exp(
        unet_all[:, 0] * pr_params["std"] + pr_params["mean"]
    ) - pr_params["epsilon"]
    unet_all_denorm[:, 1] = unet_all[:, 1] * temp_params["std"] + temp_params["mean"]
    unet_all_denorm[:, 0] = np.where(unet_all_denorm[:, 0] < 0, 0, unet_all_denorm[:, 0])
    unet_all_denorm[:, 0] = np.where(
        swiss_mask_np[None, :, :], unet_all_denorm[:, 0], np.nan
    )
    unet_all_denorm[:, 1] = np.where(
        swiss_mask_np[None, :, :], unet_all_denorm[:, 1], np.nan
    )

    ds_unet = xr.Dataset(
        {
            "precip": (("time", y_dim, x_dim), unet_all_denorm[:, 0]),
            "temp":   (("time", y_dim, x_dim), unet_all_denorm[:, 1]),
        },
        coords={"time": times, y_dim: y_coords, x_dim: x_coords},
    )
    encoding_unet = {"precip": {"_FillValue": np.nan}, "temp": {"_FillValue": np.nan}}
    ds_unet.to_netcdf(unet_nc_path, encoding=encoding_unet)

    ddim_all[:, :, 0] = np.where(ddim_all[:, :, 0] < 0, 0, ddim_all[:, :, 0])
    ddim_all[:, :, 0] = np.where(
        swiss_mask_np[None, None, :, :], ddim_all[:, :, 0], np.nan
    )
    ddim_all[:, :, 1] = np.where(
        swiss_mask_np[None, None, :, :], ddim_all[:, :, 1], np.nan
    )

    ds_ddim = xr.Dataset(
        {
            "precip": (("time", "sample", y_dim, x_dim), ddim_all[:, :, 0]),
            "temp":   (("time", "sample", y_dim, x_dim), ddim_all[:, :, 1]),
        },
        coords={
            "time": times,
            "sample": np.arange(num_samples),
            y_dim: y_coords,
            x_dim: x_coords,
        },
    )
    encoding_ddim = {"precip": {"_FillValue": np.nan}, "temp": {"_FillValue": np.nan}}
    ds_ddim.to_netcdf(ddim_nc_path, encoding=encoding_ddim)

if __name__ == "__main__":
    main()
