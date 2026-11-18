This repository concerns the accompanying paper :

## ALP-FINEv1.0: Investigating kilometre-scale super-resolution of bias-corrected regional climate projections over Switzerland

In order to follow the code, please read the following carefully. Please note that all model training scripts use Hydra configuration manager. Before running any training or inference, you must supply paths to your local data and checkpoint directories. **No hardcoded paths should remain** when running on a new machine/cluster.

1. ## Creating the CUDA compatible environment : 

All dependencies are managed via mamba on the Curnagl cluster where the models were trained. Please note that 'pip' has been used here as an additional package manager, and that packages installed with 'pip' are managed independently from 'conda-forge' channel. 

To recreate our environment:

```bash
mamba env create -f alpfine.yml
```


To activate the new environment : 


```bash
mamba activate alpfine
```

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

2. ## Preprocessing MeteoSwiss Spatial Analysis (MCH, OBS) for training the SR models

Please put your data in the data/ folder. The scripts for preprocessing the MeteoSwiss Spatial Analysis dataset (OBS) have been provided under ALP-FINEv1.0/Preprocessing. The two bash scripts, i.e. bicubic and bilinear interpolation are used while running the processing_dataset_1971_2023_12km.py script. Note that the dataset preprocessing could potentially differ very slightly depending on the source (eg. the NAS server of your cluster if your university has this dataset, or the Open Data Portal of MeteoSwiss). 

The expected preprocessed files in the current repo under `data_dir/preprocessed` are :

```
Downscaling/ALP-FINEv1.0/data/ : 

  RhiresD_bilinear_input_train_scaled.nc
  RhiresD_bilinear_input_val_scaled.nc
  RhiresD_bilinear_input_test_scaled.nc
  TabsD_bilinear_input_train_scaled.nc
  TabsD_bilinear_input_val_scaled.nc
  TabsD_bilinear_input_test_scaled.nc
  RhiresD_bilinear_target_train_scaled.nc
  RhiresD_bilinear_target_val_scaled.nc
  RhiresD_bilinear_target_test_scaled.nc
  TabsD_bilinear_target_train_scaled.nc
  TabsD_bilinear_target_val_scaled.nc
  TabsD_bilinear_target_test_scaled.nc
  elevation.tif
```

All trained model checkpoints are saved to `trained_ckpts/` at the repository root. Pass the absolute path to this directory via `paths.ckpt_dir` when training. Pre-trained checkpoints for the UNet are provided there and can be used directly for inference (see section 6).


3. ## Training the SR models for "paired" super resolution (SR)

Data paths required for training/inference are defined using a common structure across models : `Downscaling/ALP-FINEv1.0/Downscaling_Models/<Model_Name>/configs/paths/`. 

Hyperparameters can be overridden from either the command line or by changing the config script (for submission to a batch scheduler) (ALP-FINEv1.0/Downscaling_Models/<Model_Name>/configs/<Model YAML file>.yaml) :

### U-Net

The UNet model code is provided under `Downscaling_Models/UNet/`. For training, running from the `Downscaling_Models/UNet/` directory :

An example, 

```bash
python train_UNet_bilinear.py \
    paths.data_dir=/path/to/data \
    paths.ckpt_dir=/path/to/trained_ckpts \
    experiment.batch_size=64 \
    model.lr=5e-4
```

The trained checkpoints will be saved for the U-Net model under ALP-FINEv1.0/Downscaling_Models/UNet/trained_ckpts. You can control how many top checkpoints to save with the "save_top_k" argument in the config file.


At inference, run ALP-FINEv1.0/Downscaling_Models/UNet/Inference_UNet_bilinear.py 
UNet super resolved outputs shall be saved under ALP-FINEv1.0/Downscaling_Models/UNet/UNet_downscaled_outputs

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

### DDIM and CFM : running generative super resolution models

The UNet checkpoint is required to run this section — make sure it is trained before running DDIM/CFM hierarchy. Before training or inference, edit the single paths config for each model and replace every `path_to_file/` placeholder with the absolute path to your local data dir:

- `Downscaling_Models/DDIM_conditional/configs/paths/paths_12km_bivariate_bilinear.yaml`
- `Downscaling_Models/CFM_conditional/configs/paths/paths_12km_bivariate_bilinear.yaml`


Run from the respective model directory (set `PYTHONPATH` to the repo root first):

```bash
export PYTHONPATH=/path/to/ALP-FINEv1.0

python train.py --config-name DDIM_bivariate_config_bilinear.yaml

python train.py --config-name FM_bivariate_config_bilinear.yaml
```

 For SLURM submission, you can customise and use `DDIM_conditional/DDIM_trainer_sweeps_12km.sh` and `CFM_conditional/FM_trainer_sweeps_12km.sh`.


At inference, three inference scripts exist per model. 


`inference_allframes_etaxx.py` / `inference_allframes.py`  Full inference
 `inference_single_frame_hierarchy.py`  Single-frame inference , mostly for visual inspection
 `experiment_Nsteps_Nsamples.py`  for sensitivity experiments , for selecting the number of steps and number of samples to generate per frame from the generative models 

Release Zenodo link (archives with explanation)

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

4.	## Bias correcting RegCM5.0 runs over the Swiss domain with SBCK library and three bias correction (BC) methods

 xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

5.	## BC + SR with CFM and DDIM, each model saved separately, paths corrected, correct paths

Release projections (Zenodo packet)

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

6.	## Pedagogical notebook reproducing key figures

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
