from typing import Any

import torch
from lightning import LightningModule

from .components.unet import DownscalingUnet


class DownscalingUnetLightning(LightningModule):

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        features=[64, 128, 256, 512],
        channel_names=None,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.unet = DownscalingUnet(in_ch, out_ch, features)


        self.loss_fn = torch.nn.MSELoss(reduction="mean")
        self.channel_names = channel_names if channel_names is not None else [f"channel_{i}" for i in range(out_ch)]

    def forward(self, x):
        return self.unet(x)

    def weighted_loss(self, y_hat, y):
        per_channel_losses = []
        for i in range(y_hat.shape[1]):
            loss = self.loss_fn(y_hat[:, i, ...], y[:, i, ...])
            per_channel_losses.append(loss)
        total_loss = torch.mean(torch.stack(per_channel_losses))
        return total_loss

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.weighted_loss(y_hat, y)
        self.log("train_loss", loss, on_epoch=True, prog_bar=True)

        for i, name in enumerate(self.channel_names):
            mse = self.loss_fn(y_hat[:, i, ...], y[:, i, ...])
            self.log(f"train/{name}_mse", mse, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.weighted_loss(y_hat, y)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)

        for i, name in enumerate(self.channel_names):
            mse = self.loss_fn(y_hat[:, i, ...], y[:, i, ...])
            self.log(f"val/{name}_mse", mse, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.weighted_loss(y_hat, y)
        self.log("test/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=getattr(self.hparams, "lr_scheduler", {}).get("factor", 0.5),
            patience=getattr(self.hparams, "lr_scheduler", {}).get("patience", 3),
            min_lr=getattr(self.hparams, "lr_scheduler", {}).get("min_lr", 1e-6),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }


    def last_layer(self):
        return self.unet.outputs
