This repository concerns the accompanying paper :

## ALP-FINEv1.0: Investigating kilometre-scale super-resolution of bias-corrected regional climate projections over Switzerland

All model training scripts use Hydra configuration manager. Before running any training or inference, you must supply paths to your local data and checkpoint directories. **No hardcoded paths should remain** when running on a new machine/cluster.

1. ## Creating the CUDA compatible environment : 

All dependencies are managed via mamba on the Curnagl cluster where the models were trained. `pip` is used as an additional package manager independently from `conda-forge`.

```bash
mamba env create -f alpfine.yml
mamba activate alpfine
```

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

2. ## Preprocessing MeteoSwiss Spatial Analysis (MCH, OBS) for training the SR models

Preprocessing scripts are provided under `ALP-FINEv1.0/Preprocessing`. The bicubic and bilinear interpolation bash scripts are used alongside `processing_dataset_1971_2023_12km.py`. Note that preprocessing may differ slightly depending on the data source (NAS server or MeteoSwiss Open Data Portal).

Place your data in `data/`. Expected preprocessed files under `data_dir/preprocessed`:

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

All trained model checkpoints are saved to `trained_ckpts/` at the repository root. Pass the absolute path via `paths.ckpt_dir` when training. Pre-trained UNet checkpoints are provided there for direct inference (see section 6).


3. ## Training the SR models for "paired" super resolution (SR)

Data paths are defined per model under `Downscaling/ALP-FINEv1.0/Downscaling_Models/<Model_Name>/configs/paths/`. Hyperparameters can be overridden from the command line or via the config YAML (`ALP-FINEv1.0/Downscaling_Models/<Model_Name>/configs/<Model YAML file>.yaml`).

### U-Net

Model code is under `Downscaling_Models/UNet/`. Run from that directory:

```bash
python train_UNet_bilinear.py \
    paths.data_dir=/path/to/data \
    paths.ckpt_dir=/path/to/trained_ckpts \
    experiment.batch_size=64 \
    model.lr=5e-4
```

Checkpoints are saved under `ALP-FINEv1.0/Downscaling_Models/UNet/trained_ckpts` (control count with `save_top_k` in the config).

At inference, run `ALP-FINEv1.0/Downscaling_Models/UNet/Inference_UNet_bilinear.py`. Outputs are saved under `ALP-FINEv1.0/Downscaling_Models/UNet/UNet_downscaled_outputs`.

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

### DDIM and CFM : running generative super resolution models

A trained UNet checkpoint is required. Before training or inference, replace every `path_to_file/` placeholder in the paths config for each model:

- `Downscaling_Models/DDIM_conditional/configs/paths/paths_12km_bivariate_bilinear.yaml`
- `Downscaling_Models/CFM_conditional/configs/paths/paths_12km_bivariate_bilinear.yaml`

Run from the respective model directory (set `PYTHONPATH` to the repo root first):

```bash
export PYTHONPATH=/path/to/ALP-FINEv1.0

python train.py --config-name DDIM_bivariate_config_bilinear.yaml

python train.py --config-name FM_bivariate_config_bilinear.yaml
```

For SLURM submission, use `DDIM_conditional/DDIM_trainer_sweeps_12km.sh` and `CFM_conditional/FM_trainer_sweeps_12km.sh`.

At inference, three scripts exist per model:

`inference_allframes_etaxx.py` / `inference_allframes.py`  Full inference
 `inference_single_frame_hierarchy.py`  Single-frame inference, mostly for visual inspection
 `experiment_Nsteps_Nsamples.py`  Sensitivity experiments for selecting number of steps and samples per frame

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

4. ## Bias-correcting RegCM5.0 CORDEX-CMIP6 runs over Switzerland

All scripts are in `RCM_pipeline/BC_methods/`. BC is applied at the coarse EUR-12 grid before SR inference. Paths are centrally managed via environment variables in `RCM_pipeline/BC_methods/config.py` — set these before running anything. Expected output directories:

```
RCM_pipeline/
├── CORDEX-CMIP6/       raw RegCM5.0 runs (save your raw downloaded runs here)
├── Swiss/              RegCM5.0 runs cropped 
├── Bilinear/           RegCM5.0 runs bilinearly interpolated
├── BC/                 all BC outputs using different methods including CH2025 methodological baseline
│   ├── EQM_C/          coarse EQM
│   ├── dOTC/           coarse dOTC
│   ├── CDF-t/          coarse CDF-t
│   └── EQM/            fine-scale EQM 
└── BC_SR/                    bias-corrected + super-resolved runs (ALP-FINEv1.0)
    ├── Bilinear/             bilinear SR only (contains EQM_C/, dOTC/, CDF-t/ subfolders)
    ├── Bilinear_UNet/        bilinear + UNet deterministic SR
    ├── Bilinear_UNet_DDIM/   bilinear + UNet SR + DDIM stochastic samples (10/year)
    └── Bilinear_UNet_CFM/    bilinear + UNet SR + CFM stochastic samples (10/year)
```

### Preprocess the CORDEX-CMIP6 model runs

`model_runs_preprocessing.py` crops the RegCM5.0 runs to the Swiss domain, regrids them to match the OBS reference grid (1981–2010), and converts units (K → °C for temperature, s⁻¹ → mm day⁻¹ for precipitation). Preprocessed files are saved under `RCM_pipeline/Swiss/`.

```bash
sbatch BC_methods/preprocessing_CMIP6.sh

# Or run directly from terminal 

export PYTHONPATH=/path/to/ALP-FINEv1.0
python BC_methods/model_runs_preprocessing.py
```

### Bias correct the runs

Three coarse-scale BC methods are available using the SBCK library (Robin et al., 2019): Empirical Quantile Mapping (EQM), dynamical Optimal Transport Correction (dOTC), and Cumulative Distribution Function Transform (CDF-t). Uncomment the desired method in `BC_methods/BC_slurm_allcells.sh` and submit:

```bash
sbatch BC_methods/BC_slurm_allcells.sh
```

For the methodological baseline (fine-scale EQM):

```bash
sbatch BC_methods/CH2025.sh
```

All BC outputs are saved to `RCM_pipeline/BC/` and serve as input to SR inference.

### BC + SR with CFM and DDIM generated samples for historical (1981-2010), overlapping test period (2015-2023), and projection period (2024-2099) periods (ALP-FINEv1.0)

All scripts are in `RCM_pipeline/SR_downscaling/`. Ensure `BASE_DIR` is set in the config before running. SR inference is a two-stage pipeline applied to all three BC methods (EQM_C, CDF-t, dOTC) for all model runs (EC-Earth3-Veg, MPI-ESM1-2-HR, NorESM2-MM):

1. **Bilinear interpolation + UNet SR** — deterministic, full 1981–2100 period
2. **DDIM or CFM stochastic SR**

CAUTION : Ensure the following checkpoints are available before running inference on the bias-corrected runs:

- `Downscaling_Models/UNet/trained_ckpts/*.ckpt`
- `Downscaling_Models/DDIM_conditional/trained_ckpts/*.ckpt`
- `Downscaling_Models/CFM_conditional/trained_ckpts/*.ckpt`


#### Bilinear interpolation and UNet super-resolution

`SR_det_ssp370.sh` submits a SLURM array of 12 jobs (one per 10-year block, 1981–2100), looping over all three BC methods. This step must complete before running DDIM or CFM inference.

```bash
sbatch RCM_pipeline/SR_downscaling/SR_det_ssp370.sh
```

The default mode is `unet` (bilinear CDO remapping then UNet inference). For bilinear only:

```bash
MODE=bilinear sbatch RCM_pipeline/SR_downscaling/SR_det_ssp370.sh
```

Outputs are written to:
- `RCM_pipeline/BC_SR/Bilinear/<BC_method>/` — bilinear interpolated fields
- `RCM_pipeline/BC_SR/Bilinear_UNet/<BC_method>/` — UNet super-resolved fields

#### CFM/DDIM generative super-resolution

CAUTION : Bilinear and UNet outputs must exist before running DDIM or CFM sampling.

```bash
sbatch RCM_pipeline/SR_downscaling/SR_DDIM_ssp370.sh
```
Structure: `RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/<BC_method>/`

```bash
sbatch RCM_pipeline/SR_downscaling/SR_CFM_ssp370.sh
```
Structure: similar to DDIM. Number of samples and integration/denoising steps can be set in the respective scripts. For short test runs (e.g. two years on an interactive GPU node):

```bash
bash RCM_pipeline/SR_downscaling/debug.sh
```

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

5. ## Evaluation metrics for paired and unpaired cases (PENDING finalisation of plots)

CAUTION : 

For calculating the metrics on ALP-FINEv1.0, we first pool all samples / calculate their ensemble mean. These ensemble means/pooled ensembles will then be used to calculate the respective metrics for Kiviuat

```bash
# (Bilinear, UNet, DDIM separately, preserves folder structure)

sbatch RCM_pipeline/SR_downscaling/run_summary_stats_DDIM.sh

sbatch RCM_pipeline/SR_downscaling/run_summary_stats_CFM.sh
```

Ensemble mean outputs will be saved to: `RCM_pipeline/Ensmeans_DDIM/`  or `RCM_pipeline/Ensmeans_CFM/`
Pooled ensemble outputs will be saved to : `RCM_pipeline/EnsPooled_CFM/` or `RCM_pipeline/EnsPooled_DDIM/`. 

### Overall folder tree :

```
Eval/
├── paired/                  paired SR vs OBS metrics (RMSE, SSIM, CRPS, FSS, RAPSD, PIT, PDFs)
├── unpaired/
│   ├── ddim/                distributional eval of DDIM BC+SR ensemble
│   └── cfm/                 distributional eval of CFM BC+SR ensemble (mirrors ddim/)
└── BCSR_PDF_DDIM_CFM/       delta log-PDF comparison for all model combinations
```


xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

6. ## Zenodo releases (PENDING)

Release Zenodo link (archives with explanation)
release projections


xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

7.	## Pedagogical notebook (Pending finalisation)

Jupyter notebooks reproducing the key figures from the paper are in `ALP-FINEv1.0/Notebooks/`. They read pre-computed outputs (CSVs, NPZs) from `ALP-FINEv1.0/archives/`, which contains all intermediate data required to produce the figures without re-running the full pipeline. The `archives/` folder has been released on Zenodo (see section 6). Download and unzip it into `ALP-FINEv1.0/`, then run the notebooks:

```bash
unzip archives.zip -d ALP-FINEv1.0/archives/
 ```

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
