import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import os
import hydra
import torch
import wandb

from omegaconf import DictConfig
from lightning import Trainer, LightningModule, LightningDataModule, seed_everything
from lightning.pytorch.loggers import WandbLogger
from CFM_conditional.models.components.unet import DownscalingUnet


def train(cfg: DictConfig):
    if cfg.get("seed") is not None:
        seed_everything(cfg.seed, workers=True)

    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    # UNet regressor reqd. : FM models target, .. conditioner rewd. 


    u = cfg.model.unet_regr
    unet_model = DownscalingUnet(
        in_ch=u.in_ch,
        out_ch=u.out_ch,
        features=list(u.features),
    )
    checkpoint = torch.load(u.checkpoint, map_location="cpu", weights_only=False)
    new_state_dict = {
        (k[len("unet."):] if k.startswith("unet.") else k): v
        for k, v in checkpoint["state_dict"].items()
    }
    unet_model.load_state_dict(new_state_dict, strict=True)
    print("Loaded UNet mean regression model from:", u.checkpoint)

    model: LightningModule = hydra.utils.instantiate(cfg.model, unet_regr=unet_model)

    print("DataModule val files", datamodule.val_input, datamodule.val_target)
    if isinstance(datamodule.val_input, dict):
        for k, v in datamodule.val_input.items():
            if not os.path.exists(v):
                raise FileNotFoundError(f"Val input file for {k} not found: {v}")
    if isinstance(datamodule.val_target, dict):
        for k, v in datamodule.val_target.items():
            if not os.path.exists(v):
                raise FileNotFoundError(f"Val target file for {k} not found: {v}")

    # elevation.nc must reach the conditioner
    datamodule.setup("fit")
    x, y, elev = next(iter(datamodule.train_dataloader()))
    print("batch shapes (x, y, elev):", tuple(x.shape), tuple(y.shape), tuple(elev.shape))
    expected_in_ch = cfg.model.unet_regr.get("in_ch", x.shape[1])
    expected_out_ch = cfg.model.unet_regr.get("out_ch", y.shape[1])
    assert x.shape[1] == expected_in_ch, f"x has {x.shape[1]} channels, UNet expects {expected_in_ch}"
    assert y.shape[1] == expected_out_ch, f"y has {y.shape[1]} channels, UNet outputs {expected_out_ch}"
    assert elev.shape[1] == 1, f"elev must have 1 channel, got {elev.shape[1]}"

    run_name = (
        f"FM_{cfg.model.get('fm_type', 'none')}_"
        f"{cfg.model.get('loss_type', 'none')}_"
        f"sigma{cfg.model.get('fm_sigma', 'NA')}_"
        f"bs{cfg.experiment.get('batch_size', 'NA')}_"
        f"seed{cfg.get('seed', 'NA')}_"
        f"{os.environ.get('HYDRA_JOB_NUM', '0')}_{os.getpid()}"
    )

    logger = WandbLogger(
        project=os.environ.get("WANDB_PROJECT", "SIMPLIFIED_FM_12km_bivariate"),
        log_model=True,
        name=run_name,
    )

    logger.experiment.config.update({
        # Model
        "learning_rate": cfg.model.get("lr"),
        "loss_type": cfg.model.get("loss_type"),
        "fm_type": cfg.model.get("fm_type"),
        "fm_sigma": cfg.model.get("fm_sigma"),
        "source_init": cfg.model.get("source_init"),
        "source_noise_std": cfg.model.get("source_noise_std"),
        "use_ema": cfg.model.get("use_ema"),
        "ema_decay": cfg.model.get("ema_decay"),
        # Denoiser
        "denoiser_in_channels": cfg.model.denoiser.get("in_channels"),
        "denoiser_out_channels": cfg.model.denoiser.get("out_channels"),
        "denoiser_model_channels": cfg.model.denoiser.get("model_channels"),
        "denoiser_num_res_blocks": cfg.model.denoiser.get("num_res_blocks"),
        "denoiser_attention_resolutions": cfg.model.denoiser.get("attention_resolutions"),
        "denoiser_context_ch": cfg.model.denoiser.get("context_ch"),
        "denoiser_channel_mult": cfg.model.denoiser.get("channel_mult"),
        "denoiser_num_heads": cfg.model.denoiser.get("num_heads"),
        "denoiser_dims": cfg.model.denoiser.get("dims"),
        "denoiser_use_fp16": cfg.model.denoiser.get("use_fp16"),
        # UNet regression
        "unet_regr_ckpt": u.checkpoint,
        # Experiment
        "batch_size": cfg.experiment.get("batch_size"),
        "num_workers": cfg.experiment.get("num_workers"),
        # Callbacks
        "early_stopping_patience": cfg.callbacks.early_stopping.get("patience"),
        "early_stopping_monitor": cfg.callbacks.early_stopping.get("monitor"),
        "model_checkpoint_monitor": cfg.callbacks.model_checkpoint.get("monitor"),
        "model_checkpoint_dir": cfg.callbacks.model_checkpoint.get("dirpath"),
        "model_checkpoint_filename": cfg.callbacks.model_checkpoint.get("filename"),
        # Trainer
        "trainer_accelerator": cfg.get("trainer", {}).get("accelerator", "cuda"),
        "trainer_devices": cfg.get("trainer", {}).get("devices", 1),
        "seed": cfg.get("seed"),
    })

    print("Wandb run name:", run_name)
    print("Wandb run id:", logger.experiment.id)

    callbacks = []
    if cfg.get("callbacks"):
        for cb_cfg in cfg.callbacks.values():
            callbacks.append(hydra.utils.instantiate(cb_cfg))

    trainer = Trainer(
        callbacks=callbacks,
        logger=logger,
        max_epochs=100,
        accelerator=cfg.get("trainer", {}).get("accelerator", "cuda"),
        devices=cfg.get("trainer", {}).get("devices", 1),
    )

    trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    ckpt_path = trainer.checkpoint_callback.best_model_path if hasattr(trainer, "checkpoint_callback") else None
    trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)

    if ckpt_path:
        print("Best checkpoint path:", ckpt_path)
        logger.experiment.summary["best_checkpoint_path"] = ckpt_path

    wandb.finish()


@hydra.main(version_base="1.3",
            config_path="configs",
            config_name="FM_bivariate_config_bilinear.yaml")
def main(cfg: DictConfig):
    train(cfg)


if __name__ == "__main__":
    main()