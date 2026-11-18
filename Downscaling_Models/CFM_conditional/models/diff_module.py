"""
Conditional Flow Matching from noise to the target field, conditioned on:
UNet regression output + elevation.nc -> AFNOConditionerNetCascade -> denoiser context.

Credits to torchcfm: https://github.com/atong01/conditional-flow-matching
"""

import torch
from lightning import LightningModule
from contextlib import contextmanager, nullcontext

from torchdiffeq import odeint
from torchcfm import ConditionalFlowMatcher, VariancePreservingConditionalFlowMatcher
from CFM_conditional.models.components.diff.denoiser.ema import LitEma


class FMContextual(LightningModule):
    def __init__(self,
        denoiser,
        context_encoder=None,
        unet_regr=None,
        lr_warmup=0,
        lr=1e-4,
        loss_type="l2",
        use_ema=True,
        ema_decay=0.9999,
        fm_type="cfm",
        fm_sigma=1e-7,
        source_init="noise",
        source_noise_std=1.0,
    ):
        super().__init__()
        assert context_encoder is not None, "context_encoder is required"
        assert unet_regr is not None, "unet_regr is required"
        assert len(context_encoder.proj) == 2, "conditioner needs 2 inputs: [UNet fields, elevation.nc]"

        self.denoiser = denoiser
        self.unet_regr = unet_regr
        self.unet_regr.requires_grad_(False)  # frozen baseline
        self.unet_regr.eval()
        self.conditional = True
        self.context_encoder = context_encoder
        self.lr = lr
        self.lr_warmup = lr_warmup

        self.fm_type = fm_type.lower()
        self.fm_sigma = fm_sigma
        self.source_init = source_init.lower()
        self.source_noise_std = source_noise_std

        if self.source_init != "noise":
            raise ValueError(f"Unsupported source_init='{source_init}'. Expected 'noise'.")

        if self.fm_type == "cfm":
            self.cfm = ConditionalFlowMatcher(sigma=self.fm_sigma)
        elif self.fm_type == "vpfm":
            self.cfm = VariancePreservingConditionalFlowMatcher(sigma=self.fm_sigma)
        else:
            raise ValueError(f"Unsupported fm_type='{fm_type}'. Expected one of: ['cfm', 'vpfm']")

        self.use_ema = use_ema
        if self.use_ema:
            # EMA over denoiser AND conditioner, so sampling uses consistent weights
            self.ema_modules = torch.nn.ModuleDict(
                {"denoiser": self.denoiser, "context_encoder": self.context_encoder}
            )
            self.denoiser_ema = LitEma(self.ema_modules, decay=ema_decay)
        self.loss_type = loss_type

    def train(self, mode=True):
        super().train(mode)
        self.unet_regr.eval()  # frozen baseline: BatchNorm must use running stats
        return self

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.denoiser_ema.store(self.ema_modules.parameters())
            self.denoiser_ema.copy_to(self.ema_modules)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.denoiser_ema.restore(self.ema_modules.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def make_cond(self, coarse_pred, elev):

        assert elev.ndim == 4 and elev.shape[1] == 1, f"elev must be (B,1,H,W), got {tuple(elev.shape)}"
        assert elev.shape[0] == coarse_pred.shape[0] and elev.shape[-2:] == coarse_pred.shape[-2:], \
            f"elev {tuple(elev.shape)} vs UNet out {tuple(coarse_pred.shape)}"
        return [(coarse_pred, None), (elev.to(coarse_pred.device).type_as(coarse_pred), None)]

    def apply_denoiser(self, x_noisy, t, cond=None):

        assert isinstance(cond, list) and len(cond) == 2, "cond must come from make_cond()"
        return self.denoiser(x_noisy, t, context=self.context_encoder(cond))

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

    def shared_step(self, batch):
        x, y, elev = batch  

        assert not torch.any(torch.isnan(x)).item(), "input data has NaNs"
        assert not torch.any(torch.isnan(y)).item(), "target has NaNs"

        with torch.no_grad():
            coarse_pred = self.unet_regr(x)

        context = self.context_encoder(self.make_cond(coarse_pred, elev))

        x0 = self.source_noise_std * torch.randn_like(y) 

        t, x_t, u_t = self.cfm.sample_location_and_conditional_flow(x0, y)  

        pred = self.denoiser(x_t, t.view(-1, 1, 1, 1), context=context)
        return self.get_loss(pred, u_t)

    @torch.no_grad()
    def sample(self, x, elev, num_steps=10, use_ema=True, init_noise_std=None, solver="rk4"):
        """x: UNet input (B,3,H,W) as in training; elev: (B,1,H,W) from elevation.nc.
        Returns the generated target field (B,2,H,W)."""
        coarse_pred = self.unet_regr(x)

        std = self.source_noise_std if init_noise_std is None else init_noise_std
        x0 = std * torch.randn_like(coarse_pred)
        t_span = torch.linspace(0.0, 1.0, num_steps + 1, device=x0.device, dtype=x0.dtype)

        with self.ema_scope() if use_ema else nullcontext():
            # context is computed inside the EMA scope: conditioner and denoiser both use EMA weights
            context = self.context_encoder(self.make_cond(coarse_pred, elev))

            def ode_fn(t, xt):
                t_batch = t.expand(xt.shape[0]).view(-1, 1, 1, 1)
                return self.denoiser(xt, t_batch, context=context)

            trajectory = odeint(ode_fn, x0, t_span, method=solver)
        return trajectory[-1]  # generated target field

    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        torch.manual_seed(batch_idx)
        loss = self.shared_step(batch)
        with self.ema_scope():
            torch.manual_seed(batch_idx)
            loss_ema = self.shared_step(batch)
        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True}
        self.log("val/loss", loss, **log_params, sync_dist=True)
        self.log("val/loss_ema", loss_ema, **log_params, sync_dist=True)

    def test_step(self, batch, batch_idx):
        torch.manual_seed(batch_idx)
        loss = self.shared_step(batch)
        with self.ema_scope():
            torch.manual_seed(batch_idx)
            loss_ema = self.shared_step(batch)
        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True}
        self.log("test/loss", loss, **log_params, sync_dist=True)
        self.log("test/loss_ema", loss_ema, **log_params, sync_dist=True)

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.denoiser_ema(self.ema_modules)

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

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure, **kwargs):
        if self.trainer.global_step < self.lr_warmup:
            lr_scale = (self.trainer.global_step + 1) / self.lr_warmup
            for pg in optimizer.param_groups:
                pg['lr'] = lr_scale * self.lr

        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure, **kwargs)