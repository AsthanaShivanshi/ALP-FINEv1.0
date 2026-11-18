import argparse
import gc
import json
import os
import pathlib
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import properscoring as ps
import torch
import xarray as xr
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity as sk_ssim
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
OUTPUT_DIR      = Path(_paths.inference.output_dir) / "Valset_Experiments"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_SEED = 42
DEFAULT_YEAR = 2012

PRECIP_MIN_MEAN= 0.05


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

# metrics : direct functiuons from cobweb script..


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
    """obs: (T,H,W); pred: (S,T,H,W) or (T,H,W).
    SSIM per frame and per member, then one mean (as in cobweb_metrics)."""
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
    """obs: (T,H,W); pred: (S,T,H,W) or (T,H,W) (deterministic -> 1 member -> MAE for Unet asnd interp. )."""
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


# ----------------------------- models ----------------------------------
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


# ----------------------------- data ------------------------------------
def prepare_data(cfg, year):
    # The validation files are passed through the "test" slots, exactly like
    # inference_allframes.py, so that both data modules expose `test_dataset`.
    input_paths = {
        "precip": str(_paths.data.val.input.precip),
        "temp":   str(_paths.data.val.input.temp),
    }
    target_paths = {
        "precip": str(_paths.data.val.target.precip),
        "temp":   str(_paths.data.val.target.temp),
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

    with xr.open_dataset(target_paths["precip"]) as ds:
        times = ds["time"].load().values
    year_mask = (times >= np.datetime64(f"{year}-01-01")) & (
        times < np.datetime64(f"{year + 1}-01-01")
    )
    indices = np.where(year_mask)[0]
    if len(indices) == 0:
        raise ValueError(f"No validation frames found for year {year}.")

    return {
        "unet_dm": unet_dm,
        "fm_dm": fm_dm,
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
    """arr: (T,S,2,H,W) or (T,2,H,W)."""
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


# ----------------------------- main ------------------------------------
@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_steps", type=int, required=True)
    parser.add_argument("--num_samples", type=int, required=True)
    parser.add_argument("--solver", type=str, default="rk4")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"Using random seed: {args.seed}")

    cfg = OmegaConf.load(pathlib.Path(__file__).parent / "configs/FM_bivariate_config_bilinear.yaml")
    data = prepare_data(cfg, args.year)
    fm = load_models(cfg)
    print("FM ready")

    unet_dm, fm_dm = data["unet_dm"], data["fm_dm"]
    pr_params, temp_params = data["pr_params"], data["temp_params"]
    indices, times = data["indices"], data["times"]
    N = len(indices)
    noise_std = cfg.model.source_noise_std

    x0, _, _ = fm_dm.test_dataset[int(indices[0])]
    h, w = x0.shape[-2:]
    swiss_mask = fit_mask(data["swiss_mask"], (h, w))



    unet_all = np.empty((N, 2, h, w), dtype=np.float32)
    fm_all = np.empty((N, args.num_samples, 2, h, w), dtype=np.float32)
    target_all = np.empty((N, 2, h, w), dtype=np.float32)

    t0 = time.time()
    for k, idx in enumerate(tqdm(indices, desc=f"steps={args.num_steps} samples={args.num_samples}")):
        idx = int(idx)
        unet_x = unet_dm.test_dataset[idx][0]
        _, frame_target, elev = fm_dm.test_dataset[idx]

        unet_x = unet_x.unsqueeze(0).to(DEVICE)
        elev = torch.as_tensor(elev, dtype=torch.float32)
        if elev.ndim == 2:
            elev = elev.unsqueeze(0)
        elev = elev.unsqueeze(0).to(DEVICE)

        unet_pred = fm.unet_regr(unet_x)
        if not torch.isfinite(unet_pred).all():
            raise ValueError(f"Nonfinite UNet prediction at frame {idx}.")
        unet_all[k] = unet_pred[0].cpu().numpy()
        target_all[k] = frame_target[:2].cpu().numpy()

        scope = fm.ema_scope() if cfg.model.use_ema else nullcontext()
        with scope:
            # context is computed inside the EMA scope: denoiser and conditioner both use EMA weights
            context = fm.context_encoder(fm.make_cond(unet_pred, elev))
            for j in range(args.num_samples):
                gen = torch.Generator(device=DEVICE).manual_seed(
                    args.seed + idx * args.num_samples + j
                )
                noise = noise_std * torch.randn(
                    unet_pred.shape, device=DEVICE, generator=gen
                )
                sample = sample_field(fm, context, noise, args.num_steps, args.solver)
                fm_all[k, j] = sample[0].cpu().numpy()

    elapsed = time.time() - t0

    fm_phys = denormalize(fm_all, pr_params, temp_params)
    unet_phys = denormalize(unet_all, pr_params, temp_params)
    target_phys = denormalize(target_all, pr_params, temp_params)

    for arr in (fm_phys, unet_phys):
        arr[..., 0, :, :] = np.maximum(arr[..., 0, :, :], 0)

    for arr in (fm_phys, unet_phys, target_phys):
        arr[..., :, :, :] = np.where(swiss_mask, arr, np.nan)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"year{args.year}_steps{args.num_steps}_samples{args.num_samples}_solver{args.solver}"
    unet_nc = OUTPUT_DIR / f"unet_downscaled_val_set_year_{args.year}.nc"
    fm_nc = OUTPUT_DIR / f"fm_samples_{tag}.nc"
    metrics_csv = OUTPUT_DIR / f"fm_inference_experiment_results_{tag}.csv"

    if not unet_nc.exists():
        save_nc(unet_nc, unet_phys, times, data["ys"], data["xs"], data["y_dim"], data["x_dim"])
    save_nc(fm_nc, fm_phys, times, data["ys"], data["xs"], data["y_dim"], data["x_dim"])

    pred_temp = np.moveaxis(fm_phys[:, :, 1], 1, 0)    # (S,T,H,W)
    pred_precip = np.moveaxis(fm_phys[:, :, 0], 1, 0)
    ref_temp, ref_precip = target_phys[:, 1], target_phys[:, 0]

    row = {
        "num_steps": args.num_steps,
        "num_samples": args.num_samples,
        "inference_time_mins": elapsed / 60.0,
        "nc_file": str(fm_nc),
        "SSIM_temp_FM": ssim_score(ref_temp, pred_temp),
        "SSIM_precip_FM": ssim_score(ref_precip, pred_precip, is_precip=True),
        "CRPS_temp_FM": crps_score(ref_temp, pred_temp),
        "CRPS_precip_FM": crps_score(ref_precip, pred_precip),
        "SSIM_temp_UNet": ssim_score(ref_temp, unet_phys[:, 1]),
        "SSIM_precip_UNet": ssim_score(ref_precip, unet_phys[:, 0], is_precip=True),
        "CRPS_temp_UNet": crps_score(ref_temp, unet_phys[:, 1]),
        "CRPS_precip_UNet": crps_score(ref_precip, unet_phys[:, 0]),
    }


    pd.DataFrame([row]).to_csv(metrics_csv, index=False)
    print(f"Metrics saved to {metrics_csv}")
    print(f"[Timing] FM inference: {elapsed:.2f} s ({elapsed / 60:.2f} min)")

    del fm_all, fm_phys, unet_all, unet_phys
    gc.collect()


if __name__ == "__main__":
    main()
