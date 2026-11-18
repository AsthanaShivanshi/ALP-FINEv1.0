import argparse
import json
import os
import pathlib
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf
from torchdiffeq import odeint
from tqdm import tqdm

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


def load_models(cfg):
    u = cfg.model.unet_regr
    unet = DownscalingUnet(in_ch=u.in_ch, out_ch=u.out_ch, features=list(u.features))
    sd = torch.load(UNET_CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"]
    sd = {(k[len("unet."):] if k.startswith("unet.") else k): v for k, v in sd.items()}
    unet.load_state_dict(sd, strict=True)

    import hydra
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


def save_nc_for_allframes(path, arr, times, ys, xs, y_dim, x_dim):
    dims = ("time", "sample", y_dim, x_dim)
    coords = {
        "time": times,
        "sample": np.arange(arr.shape[1]),
        y_dim: ys,
        x_dim: xs,
    }
    ds = xr.Dataset(
        {
            "precip": (dims, arr[..., 0, :, :]),
            "temp": (dims, arr[..., 1, :, :]),
        },
        coords=coords,
    )
    ds.to_netcdf(path, encoding={v: {"_FillValue": np.nan} for v in ("precip", "temp")})
    print(f"Saved {path}")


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

    with xr.open_dataset(_paths.inference.swiss_mask) as ds:
        swiss = ds["TabsD"].values
        if swiss.ndim == 3:
            swiss = swiss[0]
        swiss_mask = np.isfinite(swiss) & (swiss > 0)
        y_dim, x_dim = ds["TabsD"].dims[-2], ds["TabsD"].dims[-1]
        ys, xs = ds[y_dim].values, ds[x_dim].values

    return unet_dm, fm_dm, target_paths, pr_params, temp_params, swiss_mask, ys, xs, y_dim, x_dim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_steps", type=int, default=10)
    parser.add_argument("--num_samples", type=int, default=10)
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

    unet_dm, fm_dm, target_paths, pr_params, temp_params, swiss_mask, ys, xs, y_dim, x_dim = data
    n_frames = len(fm_dm.test_dataset)

    with xr.open_dataset(target_paths["precip"]) as ds:
        times = ds["time"].load().values

    x0, _, _ = fm_dm.test_dataset[0]
    h, w = x0.shape[-2:]
    mask = fit_mask(swiss_mask, (h, w))

    fm_all = np.empty((n_frames, args.num_samples, 2, h, w), dtype=np.float32)
    noise_std = cfg.model.source_noise_std

    t0 = time.time()
    with torch.no_grad():
        for idx in tqdm(range(n_frames), desc="Downscaling"):
            unet_x = unet_dm.test_dataset[idx][0]
            _, _, elev = fm_dm.test_dataset[idx]

            unet_x = unet_x.unsqueeze(0).to(DEVICE)
            elev = torch.as_tensor(elev, dtype=torch.float32)
            if elev.ndim == 2:
                elev = elev.unsqueeze(0)
            elev = elev.unsqueeze(0).to(DEVICE)

            unet_pred = fm.unet_regr(unet_x)

            scope = fm.ema_scope() if cfg.model.use_ema else nullcontext()
            with scope:
                # context inside the EMA scope: conditioner and denoiser both use EMA weights
                context = fm.context_encoder(fm.make_cond(unet_pred, elev))
                for j in range(args.num_samples):
                    gen = torch.Generator(device=DEVICE).manual_seed(
                        args.seed + idx * args.num_samples + j
                    )
                    noise = noise_std * torch.randn(
                        unet_pred.shape, device=DEVICE, generator=gen
                    )
                    sample = sample_field(fm, context, noise, args.num_steps, args.solver)
                    fm_all[idx, j] = sample[0].cpu().numpy()  # generated target field

    elapsed = time.time() - t0

    fm_phys = denormalize(fm_all, pr_params, temp_params)
    fm_phys[:, :, 0] = np.maximum(fm_phys[:, :, 0], 0)
    fm_phys = np.where(mask[None, None, None], fm_phys, np.nan)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_nc_for_allframes(
        OUTPUT_DIR / f"L2_fm_downscaled_test_set_allframes_steps{args.num_steps}_samples{args.num_samples}.nc",
        fm_phys,
        times,
        ys,
        xs,
        y_dim,
        x_dim,
    )
    print(f"[Timing] FM inference: {elapsed:.2f} s ({elapsed / 60:.2f} min)")


if __name__ == "__main__":
    main()
