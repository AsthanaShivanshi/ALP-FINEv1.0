import os
import xarray as xr
import rasterio
import numpy as np
from torch.utils.data import DataLoader
from lightning import LightningDataModule
from CFM_conditional.Downscaling_Dataset_Prep import DownscalingDataset


class DownscalingDataModule(LightningDataModule):
    def __init__(
        self,
        train_input,
        train_target,
        val_input=None,
        val_target=None,
        test_input=None,
        test_target=None,
        elevation=None,         # elevation.nc  -> FM conditioning
        unet_elevation=None,    # elevation.tif -> UNet input channel
        batch_size=32,
        num_workers=4,
        preprocessing=None,
    ):
        super().__init__()
        self.train_input = train_input or {}
        self.train_target = train_target or {}
        self.val_input = val_input or {}
        self.val_target = val_target or {}
        self.test_input = test_input or {}
        self.test_target = test_target or {}
        self.elevation = elevation
        self.unet_elevation = unet_elevation
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.preprocessing = preprocessing or {}

    @staticmethod
    def _load_elevation(path):
        """Load a .nc ('height', dims E/N) or .tif as a 2D (rows, cols) float32 array."""
        if path is None:
            return None
        if not (isinstance(path, str) and os.path.exists(path)):
            raise FileNotFoundError(f"Elevation file not found: {path}")

        if os.path.splitext(path)[1].lower() in (".tif", ".tiff"):
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
        else:
            ds = xr.open_dataset(path, decode_times=False)
            da = ds["height"] if "height" in ds.data_vars else list(ds.data_vars.values())[0]
            if "N" in da.dims and "E" in da.dims:
                da = da.transpose(..., "N", "E")  # rows = N, cols = E
            arr = np.asarray(da.values, dtype=np.float32)
            while arr.ndim > 2:
                arr = np.squeeze(arr, axis=0)

        print(f"[DataModule] {os.path.basename(path)}: shape={arr.shape}, "
              f"min={np.nanmin(arr):.1f}, max={np.nanmax(arr):.1f}")
        return arr

    def setup(self, stage=None):

        if self.elevation is None or self.unet_elevation is None:
            raise ValueError("Both elevation.nc (conditioning) and UNet tif version is reqd. ")

        elev_nc = self._load_elevation(self.elevation)
        elev_tif = self._load_elevation(self.unet_elevation)

        def _open_dict(d):
            out = {}
            for k, v in d.items():
                ds = xr.open_dataset(v, decode_times=False) if isinstance(v, str) else v
                if isinstance(ds, xr.Dataset):
                    out[k] = ds[k] if k in ds.data_vars else list(ds.data_vars.values())[0]
                else:
                    out[k] = ds
            return out

        def _cfg_vars(in_dict, tgt_dict):
            return {
                "variables": {
                    "input": {k: None for k in in_dict},
                    "target": {k: None for k in tgt_dict},
                },
                "preprocessing": self.preprocessing,
            }

        def _build(inp, tgt):
            i, t = _open_dict(inp), _open_dict(tgt)
            return DownscalingDataset(
                i, t, _cfg_vars(i, t),
                elevation_path=elev_nc,
                unet_elevation=elev_tif,
            )

        self.train_dataset = _build(self.train_input, self.train_target) if (self.train_input and self.train_target) else None
        self.val_dataset = _build(self.val_input, self.val_target) if (self.val_input and self.val_target) else None
        self.test_dataset = _build(self.test_input, self.test_target) if (self.test_input and self.test_target) else None

    def _loader(self, ds, shuffle):
        if ds is None:
            return None
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=(self.num_workers > 0))

    def train_dataloader(self):
        return self._loader(self.train_dataset, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, False)