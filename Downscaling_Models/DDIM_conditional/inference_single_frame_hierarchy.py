import argparse
import json
import os
import pathlib
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity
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


UNET_OUTPUT_PATH = Path(_paths.inference.unet_output)
UNET_CHECKPOINT  = Path(_paths.inference.unet_checkpoint)
DDIM_CHECKPOINT  = Path(_paths.inference.ddim_checkpoint)
OUTPUT_DIR       = Path(_paths.inference.output_dir)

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


def compute_metrics(pred, target, mask):
    valid = mask & np.isfinite(pred) & np.isfinite(target)
    if not valid.any():
        return {"MAE": np.nan, "PSNR": np.nan, "SSIM": np.nan}

    error = pred[valid].astype(np.float64) - target[valid].astype(np.float64)
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error**2))

    data_range = float(np.ptp(target[valid]))
    if mse == 0:
        psnr = np.inf
    elif data_range > 0:
        psnr = float(10 * np.log10(data_range**2 / mse))
    else:
        psnr = np.nan

    ssim = np.nan
    if data_range > 0 and min(target.shape) >= 7:
        target_filled = np.where(valid, target, np.mean(target[valid]))
        pred_filled = np.where(valid, pred, np.mean(pred[valid]))
        _, ssim_map = structural_similarity(
            target_filled,
            pred_filled,
            data_range=data_range,
            full=True,
        )

        # Exclude windows touching masked pixels or image boundaries.
        window_valid = np.zeros_like(valid)
        interior = np.ones(
            (valid.shape[0] - 6, valid.shape[1] - 6), dtype=bool
        )
        for row in range(7):
            for col in range(7):
                interior &= valid[
                    row:row + interior.shape[0],
                    col:col + interior.shape[1],
                ]
        window_valid[3:-3, 3:-3] = interior
        if window_valid.any():
            ssim = float(np.mean(ssim_map[window_valid]))

    return {"MAE": mae, "PSNR": psnr, "SSIM": ssim}


def fit_mask(mask, shape):
    height, width = shape
    row = (mask.shape[0] - height) // 2
    col = (mask.shape[1] - width) // 2
    return mask[row:row + height, col:col + width]


def load_unet_visualization(frame_time, reference):
    with xr.open_dataset(UNET_OUTPUT_PATH) as ds:
        frame = ds.sel(time=frame_time)
        fields = []
        for aliases in (("RhiresD", "precip"), ("TabsD", "temp")):
            name = next((name for name in aliases if name in ds.data_vars), None)
            if name is None:
                raise ValueError(
                    f"Missing saved UNet variable {aliases}; "
                    f"available: {list(ds.data_vars)}"
                )

            field = frame[name].transpose(*reference.dims)
            fields.append(field.values.astype(np.float32))
    return np.stack(fields)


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
    missing = [
        key for key in incompatible.missing_keys
        if key != "loss_weights"
    ]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"UNet checkpoint mismatch:\n"
            f"Missing: {missing}\n"
            f"Unexpected: {incompatible.unexpected_keys}"
        )

    training_unet.eval()
    training_unet.requires_grad_(False)

    ddim = DDIMResidualContextual(
        denoiser=denoiser,
        context_encoder=conditioner,
        unet_regr=training_unet.unet,
        sampler_cfg={
            "schedule": "cosine",
            "device": str(DEVICE),
            "ddim_num_steps": 50,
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

    if len(unet_dm.test_dataset) != len(ddim_dm.test_dataset):
        raise ValueError("UNet and DDIM test dataset lengths differ.")

    with open(_paths.inference.pr_params) as f:
        pr_params = json.load(f)
    with open(_paths.inference.temp_params) as f:
        temp_params = json.load(f)

    with xr.open_dataset(_paths.data.train.target.precip) as ds:
        precip_mask = np.isfinite(ds["RhiresD"].isel(time=0).values)

    with xr.open_dataset(_paths.inference.swiss_mask) as ds:
        swiss = ds["TabsD"].values
        if swiss.ndim == 3:
            swiss = swiss[0]
        swiss_mask = np.isfinite(swiss) & (swiss > 0)

    return (
        unet_dm,
        ddim_dm,
        target_paths,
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



def print_metrics(idx, metrics):
    for metric in ("MAE", "PSNR", "SSIM"):
        print(f"\n{metric} — frame {idx}")
        print(f"{'Output':>14} | {'Precip':>12} | {'Temp':>12}")
        print("-" * 46)
        for label, values in metrics.items():
            print(
                f"{label:>14} | {values['Precip'][metric]:12.4f} | "
                f"{values['Temp'][metric]:12.4f}"
            )


def save_plot(idx, frame_time, fields, masks, target):
    labels = list(fields)
    fig, axes = plt.subplots(
        len(labels), 2,
        figsize=(10, 3 * len(labels)),
        dpi=150,
        squeeze=False,
    )
    for channel, name in enumerate(CHANNEL_NAMES):
        valid = masks[name] & np.isfinite(target[channel])

        vmin = float(target[channel][valid].min())
        vmax = float(target[channel][valid].max())

        for row, label in enumerate(labels):
            image = np.where(masks[name], fields[label][channel], np.nan)
            im = axes[row, channel].imshow(
                np.flipud(image),
                cmap="coolwarm",
                vmin=vmin,
                vmax=vmax,
            )
            axes[row, channel].set_title(f"{label}: {name}")
            axes[row, channel].axis("off")

        fig.colorbar(
            im, ax=axes[:, channel].tolist(), fraction=0.02, pad=0.01
        ).ax.set_ylabel(name)

    fig.suptitle(f"Frame {idx} — {str(frame_time)[:10]}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"debug_output_{idx}_model_l2_cosine.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {path}")


@torch.no_grad()
def process_frame(idx, steps, seed, models, data):
    unet, ddim, sampler = models
    (
        unet_dm, ddim_dm, target_paths,
        pr_params, temp_params, precip_mask, swiss_mask,
    ) = data

    unet_inputs, _ = unet_dm.test_dataset[idx]
    ddim_inputs, frame_target, elevation = get_ddim_frame(
        ddim_dm.test_dataset, idx
    )

    unet_pred = ddim.unet_regr(ddim_inputs.unsqueeze(0).to(DEVICE))


    elevation = elevation.unsqueeze(0).to(DEVICE)
    context = [(unet_pred, None), (elevation, None)]


    sample_shape = tuple(unet_pred.shape[1:])

    target_np = frame_target[:2].cpu().numpy()

    with xr.open_dataset(target_paths["precip"]) as ds:
        reference = ds["RhiresD"].isel(time=idx).load()
        frame_time = ds["time"].values[idx]

    saved_unet = load_unet_visualization(frame_time, reference)

    target = denormalize(target_np, pr_params, temp_params)
    coarse = denormalize(
        ddim_inputs[:2].cpu().numpy(), pr_params, temp_params
    )

    shape = target.shape[-2:]
    swiss = fit_mask(swiss_mask, shape)
    masks = {
        "Precip": swiss & fit_mask(precip_mask, shape),
        "Temp": swiss,
    }
    fields = {"Coarse": coarse, "UNet (saved)": saved_unet}

    generator = torch.Generator(device=DEVICE).manual_seed(seed + idx)
    noise = torch.randn(
        (1, *sample_shape), device=DEVICE, generator=generator
    )

    ema_scope = getattr(ddim, "ema_scope", None)
    weight_scope = ema_scope() if callable(ema_scope) else nullcontext()

    with weight_scope:
        for step in steps:
            residual, _ = sampler.sample(
                S=step,
                batch_size=1,
                shape=sample_shape,
                conditioning=context,
                eta=0.0,
                verbose=False,
                x_T=noise.clone(),
                schedule="cosine",
            )
            if residual.shape != unet_pred.shape:
                raise ValueError("Sampled residual and UNet shapes differ.")
            if not torch.isfinite(residual).all():
                raise ValueError(f"Nonfinite residual at {step} sampling steps.")

            prediction = (unet_pred + residual)[0].cpu().numpy()
            fields[f"DDIM {step}"] = denormalize(
                prediction, pr_params, temp_params
            )

    metrics = {
        label: {
            name: compute_metrics(field[channel], target[channel], masks[name])
            for channel, name in enumerate(CHANNEL_NAMES)
        }
        for label, field in fields.items()
    }
    print_metrics(idx, metrics)

    fields["Ground Truth"] = target
    save_plot(idx, frame_time, fields, masks, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx", type=int, default=0, help="Test frame index")
    parser.add_argument(
        "--all", action="store_true", help="Process every test frame"
    )
    parser.add_argument(
        "--sampling_steps", type=int, nargs="+", default=[10, 20, 50]
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if any(step < 1 or step >= 1000 for step in args.sampling_steps):
        parser.error("Sampling steps must be between 1 and 999.")
    steps = list(dict.fromkeys(args.sampling_steps))

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data = prepare_data()
    models = load_models()

    if args.all:
        indices = tqdm(
            range(len(data[1].test_dataset)), desc="Downscaling frames"
        )
    else:
        indices = [args.idx]

    for idx in indices:
        process_frame(idx, steps, args.seed, models, data)


if __name__ == "__main__":
    main()