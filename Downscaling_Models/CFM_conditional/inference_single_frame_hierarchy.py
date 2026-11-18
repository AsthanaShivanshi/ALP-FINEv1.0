import argparse
import json
import os
import pathlib
import warnings
from contextlib import nullcontext
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity
from torchdiffeq import odeint

_cfg_path = pathlib.Path(__file__).parent / "configs/paths/paths_12km_bivariate_bilinear.yaml"
_paths = OmegaConf.load(_cfg_path)

warnings.filterwarnings("ignore")

from UNet.DownscalingDataModule import (
    DownscalingDataModule as UNetDataModule,
)
from CFM_conditional.DownscalingDataModule import (
    DownscalingDataModule as FMDataModule,
)
from CFM_conditional.models.components.unet import DownscalingUnet
from CFM_conditional.models.diff_module import FMContextual

UNET_CHECKPOINT = Path(_paths.inference.unet_checkpoint)
FM_CHECKPOINT   = Path(_paths.inference.fm_checkpoint)
OUTPUT_DIR      = Path(_paths.inference.output_dir)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHANNEL_NAMES = ("Precip", "Temp")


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


def compute_metrics(pred, target, mask):
    valid = mask & np.isfinite(pred) & np.isfinite(target)
    if not valid.any():
        return {"MAE": np.nan, "PSNR": np.nan, "SSIM": np.nan}

    err = pred[valid].astype(np.float64) - target[valid].astype(np.float64)
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    data_range = float(np.ptp(target[valid]))

    psnr = np.inf if mse == 0 else (float(10 * np.log10(data_range**2 / mse)) if data_range > 0 else np.nan)

    ssim = np.nan
    if data_range > 0 and min(target.shape) >= 7:
        t_fill = np.where(valid, target, np.mean(target[valid]))
        p_fill = np.where(valid, pred, np.mean(pred[valid]))
        ssim = float(structural_similarity(t_fill, p_fill, data_range=data_range))

    return {"MAE": mae, "PSNR": psnr, "SSIM": ssim}


def print_metrics(metrics):
    for metric in ("MAE", "PSNR", "SSIM"):
        print(f"\n{metric}")
        print(f"{'Output':>14} | {'Precip':>12} | {'Temp':>12}")
        print("-" * 46)
        for label, values in metrics.items():
            print(
                f"{label:>14} | {values['Precip'][metric]:12.4f} | {values['Temp'][metric]:12.4f}"
            )


def load_models(cfg):
    u = cfg.model.unet_regr
    unet = DownscalingUnet(in_ch=u.in_ch, out_ch=u.out_ch, features=list(u.features))
    sd = torch.load(UNET_CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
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
    ckpt = torch.load(FM_CHECKPOINT, map_location="cpu", weights_only=False)
    fm.load_state_dict(ckpt["state_dict"], strict=True)
    return fm.to(DEVICE).eval()


@torch.no_grad()
def sample_field(fm, context, x0, steps, solver):
    def ode_fn(t, xt):
        t_batch = t.expand(xt.shape[0]).view(-1, 1, 1, 1)
        return fm.denoiser(xt, t_batch, context=context)

    t_span = torch.linspace(0.0, 1.0, steps + 1, device=x0.device, dtype=x0.dtype)
    return odeint(ode_fn, x0, t_span, method=solver)[-1]


def prepare_data(cfg):
    input_paths = {
        "precip": str(_paths.data.test.input.precip),
        "temp":   str(_paths.data.test.input.temp),
    }
    target_paths = {
        "precip": str(_paths.data.test.target.precip),
        "temp":   str(_paths.data.test.target.temp),
    }
    kwargs = {
        "train_input": {},
        "train_target": {},
        "val_input": None,
        "val_target": None,
        "test_input": input_paths,
        "test_target": target_paths,
        "batch_size": 1,
        "num_workers": 0,
        "preprocessing": {
            "variables": OmegaConf.to_container(cfg.variables),
            "preprocessing": OmegaConf.to_container(cfg.preprocessing),
        },
    }

    unet_dm = UNetDataModule(**kwargs, elevation=str(_paths.data.static.unet_elevation))
    fm_dm = FMDataModule(
        **kwargs,
        elevation=str(_paths.data.static.elevation),
        unet_elevation=str(_paths.data.static.unet_elevation),
    )
    unet_dm.setup()
    fm_dm.setup()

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
        y_dim, x_dim = ds["TabsD"].dims[-2], ds["TabsD"].dims[-1]
        ys, xs = ds[y_dim].values, ds[x_dim].values

    return unet_dm, fm_dm, target_paths, pr_params, temp_params, precip_mask, swiss_mask, ys, xs, y_dim, x_dim


def save_plot(idx, frame_time, fields, masks, target):
    labels = list(fields.keys())
    fig, axes = plt.subplots(len(labels), 2, figsize=(10, 3 * len(labels)), dpi=150, squeeze=False)

    for channel, name in enumerate(CHANNEL_NAMES):
        valid = masks[name] & np.isfinite(target[channel])
        vmin = float(target[channel][valid].min())
        vmax = float(target[channel][valid].max())

        for row, label in enumerate(labels):
            image = np.where(masks[name], fields[label][channel], np.nan)
            im = axes[row, channel].imshow(np.flipud(image), cmap="coolwarm", vmin=vmin, vmax=vmax)
            axes[row, channel].set_title(f"{label}: {name}")
            axes[row, channel].axis("off")

        fig.colorbar(im, ax=axes[:, channel].tolist(), fraction=0.02, pad=0.01).ax.set_ylabel(name)

    fig.suptitle(f"Frame {idx} — {str(frame_time)[:10]}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"fm_single_frame_{idx}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {path}")


@torch.no_grad()
def process_frame(idx, args, fm, data, cfg):
    (
        unet_dm,
        fm_dm,
        target_paths,
        pr_params,
        temp_params,
        precip_mask,
        swiss_mask,
        ys,
        xs,
        y_dim,
        x_dim,
    ) = data

    unet_x = unet_dm.test_dataset[idx][0]
    fm_x, frame_target, elevation = fm_dm.test_dataset[idx]

    unet_pred = fm.unet_regr(unet_x.unsqueeze(0).to(DEVICE))
    elevation = torch.as_tensor(elevation, dtype=torch.float32)
    if elevation.ndim == 2:
        elevation = elevation.unsqueeze(0)
    elevation = elevation.unsqueeze(0).to(DEVICE)

    target_np = frame_target[:2].cpu().numpy()
    target = denormalize(target_np, pr_params, temp_params)
    coarse = denormalize(fm_x[:2].cpu().numpy(), pr_params, temp_params)

    with xr.open_dataset(target_paths["precip"]) as ds:
        frame_time = ds["time"].values[idx]

    shape = target.shape[-2:]
    swiss = fit_mask(swiss_mask, shape)
    masks = {
        "Precip": swiss & fit_mask(precip_mask, shape),
        "Temp": swiss,
    }

    noise_std = cfg.model.source_noise_std
    generator = torch.Generator(device=DEVICE).manual_seed(args.seed + idx)

    fields = {
        "Coarse": coarse,
        "UNet": denormalize(unet_pred[0].cpu().numpy(), pr_params, temp_params),
    }

    fm_samples = np.empty((args.num_samples, 2, shape[0], shape[1]), dtype=np.float32)

    scope = fm.ema_scope() if cfg.model.use_ema else nullcontext()
    with scope:
        # context inside the EMA scope: conditioner and denoiser both use EMA weights
        context = fm.context_encoder(fm.make_cond(unet_pred, elevation))
        for j in range(args.num_samples):
            noise = noise_std * torch.randn(unet_pred.shape, device=DEVICE, generator=generator)
            sample = sample_field(fm, context, noise, args.num_steps, args.solver)
            pred = sample[0].cpu().numpy()  # generated target field
            pred_phys = denormalize(pred, pr_params, temp_params)
            pred_phys[0] = np.maximum(pred_phys[0], 0)
            fm_samples[j] = pred_phys
            fields[f"FM {j+1}"] = pred_phys

    metrics = {
        label: {
            name: compute_metrics(field[channel], target[channel], masks[name])
            for channel, name in enumerate(CHANNEL_NAMES)
        }
        for label, field in fields.items()
    }
    print_metrics(metrics)
    save_plot(idx, frame_time, fields, masks, target)

    # mask outside Switzerland, as in experiment_Nsteps_Nsamples.py
    fm_samples = np.where(swiss, fm_samples, np.nan)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_nc = OUTPUT_DIR / f"L2_fm_single_frame_{idx}_steps{args.num_steps}_samples{args.num_samples}.nc"
    ds = xr.Dataset(
        {
            "precip": (("sample", y_dim, x_dim), fm_samples[:, 0]),
            "temp": (("sample", y_dim, x_dim), fm_samples[:, 1]),
        },
        coords={
            "sample": np.arange(args.num_samples),
            y_dim: ys,
            x_dim: xs,
        },
    )
    ds.to_netcdf(out_nc)
    print(f"Saved {out_nc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx", type=int, default=15)
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--solver", type=str, default="rk4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = OmegaConf.load(pathlib.Path(__file__).parent / "configs/FM_bivariate_config_bilinear.yaml")
    data = prepare_data(cfg)
    fm = load_models(cfg)

    process_frame(args.idx, args, fm, data, cfg)


if __name__ == "__main__":
    main()
