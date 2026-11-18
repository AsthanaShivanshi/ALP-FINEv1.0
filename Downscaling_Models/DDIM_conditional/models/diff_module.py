"""
From https://github.com/CompVis/latent-diffusion/main/ldm/models/diffusion/ddpm.py
Pared down to simplify code.

The original file acknowledges:
https://github.com/lucidrains/denoising-diffusion-pytorch/blob/7706bdfc6f527f58d33f84b7b522e61e6e3164b3/denoising_diffusion_pytorch/denoising_diffusion_pytorch.py
https://github.com/openai/improved-diffusion/blob/e94489283bb876ac1477d5dd7709bbbd2d9902ce/improved_diffusion/gaussian_diffusion.py
https://github.com/CompVis/taming-transformers
This is converted from LDM to DDIM"""

import torch
import torch.nn as nn
import numpy as np
from lightning import LightningModule
from contextlib import contextmanager
from functools import partial
from DDIM_conditional.models.components.diff.denoiser.ema import LitEma
from DDIM_conditional.models.components.diff.denoiser.ddim import DDIMSampler
from DDIM_conditional.models.components.diff.conditioner import AFNOConditionerNetCascade  # Replace with actual utility functions needed

def extract_into_tensor(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == "linear":
        betas = (
            torch.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=torch.float64) ** 2
        )

    elif schedule == "cosine":
        timesteps = (
            torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * np.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = torch.clamp(betas, min=0, max=0.999)

    elif schedule == "quadratic":
        betas = torch.linspace(linear_start, linear_end, n_timestep, dtype=torch.float64) ** 2
    else:
        raise ValueError(f"schedule '{schedule}' unknown.")
    return betas.cpu().numpy()



class DDIMResidualContextual(LightningModule):
    def __init__(self,
        denoiser,
        context_encoder=None,
        timesteps=1000,
        unet_regr=None,
        beta_schedule="linear",
        loss_type="l2",
        use_ema=True,
        lr=1e-4,
        lr_warmup=0,
        linear_start=1e-4,
        linear_end=2e-2,
        cosine_s=8e-3,
        parameterization="eps",  # all assuming fixed variance schedules
        sampler_cfg=None,
        ema_decay=0.9999,
    ):
        super().__init__()
        assert context_encoder is not None, "context_encoder is required"
        assert unet_regr is not None, "unet_regr is required"
        assert len(context_encoder.proj) == 2, "conditioner needs 2 inputs: [UNet fields, elevation.nc]"

        self.num_timesteps = timesteps
        self.denoiser = denoiser
        self.unet_regr = unet_regr
        self.unet_regr.requires_grad_(False)  # frozen baseline
        self.unet_regr.eval()
        self.conditional = True
        self.context_encoder = context_encoder
        self.lr = lr
        self.lr_warmup = lr_warmup

        assert parameterization in ["eps", "x0", "v"], 'currently only supporting "eps" and "x0" and "v"'
        self.parameterization = parameterization

        self.use_ema = use_ema
        if self.use_ema:
            self.denoiser_ema = LitEma(self.denoiser, decay=ema_decay)

        # AsthanaSh : debugging : Registering schedule and buffers BEFORE creating the sampler
        self.register_schedule(
            beta_schedule=beta_schedule, timesteps=timesteps,
            linear_start=linear_start, linear_end=linear_end, 
            cosine_s=cosine_s
        )

        self.sampler_cfg = DDIMSampler(model=self, **sampler_cfg) if sampler_cfg is not None else None

        self.loss_type = loss_type

    def train(self, mode=True):
        super().train(mode)
        self.unet_regr.eval()  # frozen baseline: BatchNorm must use running stats
        return self

    def register_schedule(self, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):

        betas = make_beta_schedule(
            beta_schedule, timesteps,
            linear_start=linear_start, linear_end=linear_end,
            cosine_s=cosine_s
        )
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])




        eps=1e-8
        alphas_cumprod = np.clip(alphas_cumprod,eps,1.0)
        alphas_cumprod_prev = np.clip(alphas_cumprod_prev,eps,1.0)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, 'alphas have to be defined for each timestep'

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.denoiser_ema.store(self.denoiser.parameters())
            self.denoiser_ema.copy_to(self.denoiser)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.denoiser_ema.restore(self.denoiser.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def make_cond(self, coarse_pred, elev):
        """Single definition of the conditioning input. Use in training AND inference."""
        assert elev.ndim == 4 and elev.shape[1] == 1, f"elev must be (B,1,H,W), got {tuple(elev.shape)}"
        assert elev.shape[0] == coarse_pred.shape[0] and elev.shape[-2:] == coarse_pred.shape[-2:], \
            f"elev {tuple(elev.shape)} vs UNet out {tuple(coarse_pred.shape)}"
        return [(coarse_pred, None), (elev.to(coarse_pred.device).type_as(coarse_pred), None)]

    def apply_denoiser(self, x_noisy, t, cond=None, return_ids=False):
        # cond must come from make_cond(): [(unet_fields, None), (elevation, None)]
        assert isinstance(cond, list) and len(cond) == 2, "cond must come from make_cond()"
        return self.denoiser(x_noisy, t, context=self.context_encoder(cond))

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )
    
    def get_v(self, x, noise, t):
        return (
                extract_into_tensor(self.sqrt_alphas_cumprod, t, x.shape) * noise -
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * x
        )
    
    def predict_start_from_z_and_v(self, x_t, t, v):
        return (
                extract_into_tensor(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v
        )

    def predict_eps_from_z_and_v(self, x_t, t, v):
        return (
                extract_into_tensor(self.sqrt_alphas_cumprod, t, x_t.shape) * v +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * x_t
        )

    def get_loss(self, pred, target, mean=True):

        if self.loss_type == 'l1':
            loss = (target - pred).abs()
            if mean:
                loss = loss.mean()
        elif self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        else:
            raise NotImplementedError(f"unknown loss type '{self.loss_type}'")
        return loss



    def p_losses(self, x_start, t, noise=None, context=None):
        if self.loss_type == 'crps':
            n_samples = 10
            samples = []
            for _ in range(n_samples):
                noise = torch.randn_like(x_start)
                x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
                denoiser_out = self.denoiser(x_noisy, t, context=context)
                samples.append(denoiser_out)
            samples = torch.stack(samples)  # [n_samples, batch, channels, ...]
            # Target depends on parameterization
            if self.parameterization == "eps":
                target = noise
            elif self.parameterization == "x0":
                target = x_start
            elif self.parameterization == "v":
                target = self.get_v(x_start, noise, t)
            else:
                raise NotImplementedError(f"Parameterization {self.parameterization} not yet supported")
            return self.get_loss(samples, target, mean=True)
        else:
            if noise is None:
                noise = torch.randn_like(x_start)
            x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
            denoiser_out = self.denoiser(x_noisy, t, context=context)
            if self.parameterization == "eps":
                target = noise
            elif self.parameterization == "x0":
                target = x_start
            elif self.parameterization == "v":
                target = self.get_v(x_start, noise, t)
            else:
                raise NotImplementedError(f"Parameterization {self.parameterization} not yet supported")
            return self.get_loss(denoiser_out, target, mean=False).mean()




    def forward(self, x, *args, **kwargs):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        return self.p_losses(x, t, *args, **kwargs)

    def shared_step(self, batch):
        x, y, elev = batch  # raises if the dataset does not return elevation.nc

        assert not torch.any(torch.isnan(x)).item(), "input data has NaNs"
        assert not torch.any(torch.isnan(y)).item(), "target has NaNs"

        with torch.no_grad():
            coarse_pred = self.unet_regr(x)  # UNet regression output (B,2,H,W)
        residual = y - coarse_pred  # Pixel-space residual

        context = self.context_encoder(self.make_cond(coarse_pred, elev))
        return self(residual, context=context)


    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    
    def validation_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        with self.ema_scope():
            loss_ema = self.shared_step(batch)
        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True}
        self.log("val/loss", loss, **log_params, sync_dist=True)
        self.log("val/loss_ema", loss_ema, **log_params, sync_dist=True)

    def test_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        with self.ema_scope():
            loss_ema = self.shared_step(batch)
        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True}
        self.log("test/loss", loss, **log_params, sync_dist=True)
        self.log("test/loss_ema", loss_ema, **log_params, sync_dist=True)

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.denoiser_ema(self.denoiser)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr,
            betas=(0.5, 0.9), weight_decay=1e-3)
        reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=3, factor=0.25
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": reduce_lr,
                "monitor": "val/loss_ema",
                "frequency": 1,
            },
        }

    def optimizer_step(
        self, 
        epoch,
        batch_idx,
        optimizer,
        optimizer_closure,
        **kwargs    
    ):
        if self.trainer.global_step < self.lr_warmup:
            lr_scale = (self.trainer.global_step+1) / self.lr_warmup
            for pg in optimizer.param_groups:
                pg['lr'] = lr_scale * self.lr

        super().optimizer_step(
            epoch, batch_idx, optimizer, optimizer_closure,
            **kwargs
        )