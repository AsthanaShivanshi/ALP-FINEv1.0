import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from skimage.transform import resize


def _to_2d(obj):
    if isinstance(obj, xr.Dataset):
        var = "height" if "height" in obj.data_vars else list(obj.data_vars)[0]
        obj = obj[var]
    arr = np.asarray(obj.values if isinstance(obj, xr.DataArray) else obj, dtype=np.float32)
    while arr.ndim > 2:
        arr = np.squeeze(arr, axis=0)
    return arr


class DownscalingDataset(Dataset):
    """Returns (x, y, elev).

    x    : (C_in [+1], H, W)  coarse inputs, plus elevation.tif as last channel (UNet input only)
    y    : (C_tg, H, W)       targets
    elev : (1, H, W)          standardised elevation.nc (DDIM conditioning only)
    """

    def __init__(self, input_ds, target_ds, config, elevation_path=None, unet_elevation=None):
        self.input_var_names = list(config["variables"]["input"].keys())
        self.target_var_names = list(config["variables"]["target"].keys())
        self.input_ds = input_ds
        self.target_ds = target_ds

        first = list(input_ds.values())[0]
        if hasattr(first, "dims") and "time" in first.dims:
            self.length = int(first.sizes["time"])
        else:
            self.length = int(first.shape[0])

        preproc = config.get("preprocessing", {}) if isinstance(config, dict) else {}
        self.nan_value = float(preproc.get("nan_value", 0.0))

        if elevation_path is None or unet_elevation is None:
            raise ValueError("Both elevation.nc (conditioning) and elevation.tif (UNet input) are required")

        # elevation.nc -> DDIM conditioning (standardised)
        arr = _to_2d(elevation_path)
        self.elev_cond = (arr - np.nanmean(arr)) / (np.nanstd(arr) + 1e-6)

        # elevation.tif -> UNet 3rd input channel
        self.unet_elev = _to_2d(unet_elevation)

    def __len__(self):
        return int(self.length)

    def _nan_fix(self, arr):
        return np.nan_to_num(
            arr, nan=self.nan_value, posinf=self.nan_value, neginf=self.nan_value
        ).astype(np.float32)

    def _fit(self, arr, H, W):
        if arr.shape != (H, W):
            arr = resize(arr, (H, W), order=1, preserve_range=True, anti_aliasing=True)
        return arr.astype(np.float32)


    def _slice(self, ds_dict, names, index):
        out = []
        for v in names:
            da = ds_dict[v]
            arr = da.isel(time=index).values if hasattr(da, "isel") else da[index]
            out.append(np.asarray(arr, dtype=np.float32))
        return out


    def __getitem__(self, index):
        input_slices = self._slice(self.input_ds, self.input_var_names, index)
        target_slices = self._slice(self.target_ds, self.target_var_names, index)

        H, W = input_slices[0].shape
        input_slices.append(self._fit(self.unet_elev, H, W))

        input_tensor = torch.from_numpy(np.stack([self._nan_fix(a) for a in input_slices]))
        target_tensor = torch.from_numpy(np.stack([self._nan_fix(a) for a in target_slices]))

        # elevation.nc must already be on the target grid (no silent resize)
        if self.elev_cond.shape != tuple(target_tensor.shape[-2:]):
            raise ValueError(f"elevation.nc {self.elev_cond.shape} != target grid {tuple(target_tensor.shape[-2:])}")
        e = torch.from_numpy(self._nan_fix(self.elev_cond)).unsqueeze(0)
        return input_tensor, target_tensor, e