import os
import json
import pathlib
import numpy as np
import torch
import xarray as xr
from tqdm import tqdm
from omegaconf import OmegaConf

from UNet.models.unet_module import DownscalingUnetLightning
from UNet.DownscalingDataModule import DownscalingDataModule


_cfg_path = pathlib.Path(__file__).parent / "configs/paths/paths_12km_bivariate_bilinear.yaml"
_paths = OmegaConf.load(_cfg_path)

Swiss_mask = xr.open_dataset(_paths.inference.swiss_mask)["TabsD"]

with open(_paths.inference.pr_params, "r") as f:
    pr_params = json.load(f)
with open(_paths.inference.temp_params, "r") as f:
    temp_params = json.load(f)

train_input_paths  = OmegaConf.to_container(_paths.data.train.input)
train_target_paths = OmegaConf.to_container(_paths.data.train.target)
val_input_paths    = OmegaConf.to_container(_paths.data.val.input)
val_target_paths   = OmegaConf.to_container(_paths.data.val.target)
test_input_paths   = OmegaConf.to_container(_paths.data.test.input)
test_target_paths  = OmegaConf.to_container(_paths.data.test.target)
elevation_path     = _paths.data.static.elevation

CKPT_PATH  = _paths.inference.checkpoint
OUTPUT_DIR = _paths.inference.output_dir


def denorm_pr(x, pr_params):
    return np.exp(x * pr_params["std"] + pr_params["mean"]) - pr_params["epsilon"]


def denorm_temp(x, params):
    return x * params["std"] + params["mean"]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dm = DownscalingDataModule(
    train_input=train_input_paths,
    train_target=train_target_paths,
    val_input=val_input_paths,
    val_target=val_target_paths,
    test_input=test_input_paths,
    test_target=test_target_paths,
    elevation=elevation_path,
    batch_size=32,
    num_workers=4,
    preprocessing={
        "variables": {
            "input":  {"precip": "RhiresD", "temp": "TabsD"},
            "target": {"precip": "RhiresD", "temp": "TabsD"},
        },
        "preprocessing": {"nan_to_num": True, "nan_value": 0.0},
    },
)

dm.setup()

test_loader = dm.test_dataloader()

all_test_inputs = []
for batch_inputs, _ in test_loader:
    all_test_inputs.append(batch_inputs)
test_inputs = torch.cat(all_test_inputs, dim=0)
N = test_inputs.shape[0]
spatial_shape = test_inputs.shape[2:]

with xr.open_dataset(test_target_paths["precip"]) as ds:
    times = ds["time"].values
with xr.open_dataset(test_input_paths["precip"]) as ds:
    lat2d = ds["lat"].values if "lat" in ds else None
    lon2d = ds["lon"].values if "lon" in ds else None

unet_all = np.empty((N, 2, *spatial_shape), dtype=np.float32)

unet_regr = DownscalingUnetLightning(
    in_ch=3,
    out_ch=2,
    features=[64, 128, 256, 512],
    channel_names=["precip", "temp"],
)

unet_regr_ckpt = torch.load(
    CKPT_PATH,
    map_location="cpu",
    weights_only=False,
)["state_dict"]

unet_regr.load_state_dict(unet_regr_ckpt, strict=False)
unet_regr = unet_regr.to(device)
unet_regr.eval()

params_list = [pr_params, temp_params]

for idx in tqdm(range(N), desc="UNet inference (test)"):
    with torch.no_grad():
        input_sample = test_inputs[idx].unsqueeze(0).to(device)
        unet_pred = unet_regr(input_sample)[0].cpu().numpy()

        unet_pred_denorm = np.empty_like(unet_pred)
        for i, params in enumerate(params_list):
            if i == 0:
                unet_pred_denorm[i] = denorm_pr(unet_pred[i], pr_params)
            else:
                unet_pred_denorm[i] = denorm_temp(unet_pred[i], params)

        unet_all[idx] = unet_pred_denorm

unet_preds_np = np.transpose(unet_all, (0, 2, 3, 1))
var_names = ["precip", "temp"]

ds_unet = xr.Dataset(
    {var: (("time", "N", "E"), unet_preds_np[:, :, :, i])
     for i, var in enumerate(var_names)},
    coords={
        "time": times,
        "N": Swiss_mask.coords["N"].values,
        "E": Swiss_mask.coords["E"].values,
        "lat": (("N", "E"), lat2d) if lat2d is not None else None,
        "lon": (("N", "E"), lon2d) if lon2d is not None else None,
    },
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

out_path = os.path.join(OUTPUT_DIR, "BILINEAR_unet_downscaled_test_set_2015_2023.nc")

ds_unet["precip"] = ds_unet["precip"].where(Swiss_mask)
ds_unet["temp"]   = ds_unet["temp"].where(Swiss_mask)

ds_unet.to_netcdf(out_path)