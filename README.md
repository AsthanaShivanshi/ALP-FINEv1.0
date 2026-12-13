This repository concerns the accompanying paper :

## ALP-FINEv1.0: Investigating kilometre-scale super-resolution for bias-corrected regional climate projections over Switzerland

All model training scripts use Hydra configuration manager. Before running any training or inference, supply paths to your local data and checkpoint directories — **no hardcoded paths should remain**.

## 1. Creating the CUDA compatible environment

```bash
mamba env create -f alpfine.yml
mamba activate alpfine
```



## 2. Preprocessing MeteoSwiss Spatial Analysis (MCH, OBS) for training the SR models

> **Run from:** `Preprocessing/`

Scripts are under `ALP-FINEv1.0/Preprocessing/`. Bicubic and bilinear bash scripts are used alongside `processing_dataset_1971_2023_12km.py`. Place data in `data/`. Expected: bilinear input/target NetCDFs for train/val/test splits per variable + `elevation.tif`.



## 3. Training the SR models for "paired" super resolution (SR)

> **Run from:** `Downscaling_Models/UNet/`, `Downscaling_Models/DDIM_conditional/`, or `Downscaling_Models/CFM_conditional/`

Paths are set per model under `configs/paths/`. Hyperparameters can be overridden from the command line or via the config YAML.

### U-Net

```bash
python train_UNet_bilinear.py \
    paths.data_dir=/path/to/data \
    paths.ckpt_dir=/path/to/trained_ckpts \
    experiment.batch_size=64 \
    model.lr=5e-4
```

Checkpoints saved under `Downscaling_Models/UNet/trained_ckpts`. Inference: `Inference_UNet_bilinear.py` → `UNet_downscaled_outputs/`.



### DDIM and CFM

A trained UNet checkpoint is required. Set `path_to_file/` placeholders in `configs/paths/paths_12km_bivariate_bilinear.yaml` for each model, then:

```bash
export PYTHONPATH=/path/to/ALP-FINEv1.0

python train.py --config-name DDIM_bivariate_config_bilinear.yaml   # DDIM
python train.py --config-name FM_bivariate_config_bilinear.yaml     # CFM
```

SLURM: `DDIM_conditional/DDIM_trainer_sweeps_12km.sh`, `CFM_conditional/FM_trainer_sweeps_12km.sh`.

Inference scripts per model:
- `inference_allframes_etaxx.py` / `inference_allframes.py` — full inference
- `inference_single_frame_hierarchy.py` — single-frame, visual inspection
- `experiment_Nsteps_Nsamples.py` — sensitivity experiments



## 4. Bias-correcting RegCM5.0 CORDEX-CMIP6 runs over Switzerland

> **Run from:** `RCM_pipeline/`

Paths are centrally managed via environment variables in `RCM_pipeline/BC_methods/config.py`. Expected directory structure:

```
RCM_pipeline/
├── CORDEX-CMIP6/       raw RCM runs will be placed here
├── Swiss/              cropped to Swiss domain
├── Bilinear/           bilinearly interpolated
├── BC/                 BC outputs (EQM_C, dOTC, CDF-t, EQM)
└── BC_SR/              BC + SR outputs (Bilinear, Bilinear_UNet, Bilinear_UNet_DDIM, Bilinear_UNet_CFM)
```

**Preprocess:**

```bash
sbatch BC_methods/preprocessing_CMIP6.sh
# or run directly:
export PYTHONPATH=/path/to/ALP-FINEv1.0
python BC_methods/model_runs_preprocessing.py
```

**Bias correction** (EQM, dOTC, CDF-t via SBCK; uncomment method in script):

```bash
sbatch BC_methods/BC_slurm_allcells.sh
sbatch BC_methods/CH2025.sh   # fine-scale EQM baseline
```

**BC + SR inference** — two stages applied to all three BC methods (EQM_C, CDF-t, dOTC) and all GCMs (EC-Earth3-Veg, MPI-ESM1-2-HR, NorESM2-MM). Requires checkpoints under `Downscaling_Models/{UNet,DDIM_conditional,CFM_conditional}/trained_ckpts/`:

```bash
sbatch RCM_pipeline/SR_downscaling/SR_det_ssp370.sh                 # bilinear + UNet (run first)
MODE=bilinear sbatch RCM_pipeline/SR_downscaling/SR_det_ssp370.sh   # bilinear only

sbatch RCM_pipeline/SR_downscaling/SR_DDIM_ssp370.sh                # DDIM sampling
sbatch RCM_pipeline/SR_downscaling/SR_CFM_ssp370.sh                 # CFM sampling

bash RCM_pipeline/SR_downscaling/debug.sh                           # short test run (2 years, interactive GPU)
```



## 5. Evaluation metrics for paired and unpaired cases

> **Run from:** each script's subdirectory (`Eval/paired/`, `Eval/unpaired/cfm/`, `Eval/unpaired/ddim/`).

Compute ensemble means / pooled ensembles before running metrics:

```bash
sbatch RCM_pipeline/SR_downscaling/run_summary_stats_DDIM.sh   # → RCM_pipeline/Ensmeans_DDIM/, EnsPooled_DDIM/
sbatch RCM_pipeline/SR_downscaling/run_summary_stats_CFM.sh    # → RCM_pipeline/Ensmeans_CFM/, EnsPooled_CFM/
```

```
Eval/
├── paired/     SR metrics (RMSE, SSIM, CRPS, RAPSD, quantile bias, cobweb)
└── unpaired/
    ├── cfm/    distributional eval of CFM BC+SR ensemble
    └── ddim/   mirrors cfm/
```



## 6. Zenodo releases

Pre-computed evaluation outputs and a sample projection subset (2085–2090, SSP3-7.0, MPI-ESM1-2-HR) are available on Zenodo (link added upon acceptance). Download and extract into `ALP-FINEv1.0/`:

```bash
tar xvzf archives.tar.gz -C /path/to/ALP-FINEv1.0/
```

```
archives/
├── data_subset/ subset of SR preprocessed dataset for reproducing some figs.
├── results/            sr/, bcsr/ (cfm/, ddim/), sensitivity_experiments/
├── sample_projections/
└── trained_ckpts/
```



## 7. Reproducing major paper figures

`Main_Plots.ipynb` at the root of the repository reads pre-computed outputs from `archives/` and renders all figures inline. Download `archives.tar.gz` from Zenodo (§6), extract into `ALP-FINEv1.0/`, activate the environment, and run top to bottom.
