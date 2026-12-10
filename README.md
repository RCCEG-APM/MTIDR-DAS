<!-- TODO before release: fill in the author names, e-mail, journal and citation marked with [ ]. -->

<p align="center">
  <img src="logo/logo.png" width="320" alt="RCCEG-APM Logo">
</p>

<div align="center">

<h1><strong>Mean-teacher-guided iterative data refinement for self-supervised distributed acoustic sensing data denoising</strong></h1>

<h4>[Author 1 Name]<sup>1,2</sup>, [Author 2 Name]<sup>1,2</sup>, and [Corresponding Author Name]<sup>1,2</sup></h4>

<h4><em>1. Research Center of Computational and Exploration Geophysics, Innovation Academy for Precision Measurement Science and Technology, Chinese Academy of Sciences, Wuhan 430077, China</em></h4>

<h4><em>2. State Key Laboratory of Precision Geodesy, Wuhan 430077, China</em></h4>

<p><em>Corresponding author: [Corresponding Author Name] (<a href="mailto:[author@apm.ac.cn]">[author@apm.ac.cn]</a>)</em></p>

</div>

---

## Overview

This repository provides the official implementation of **MTIDR** (Mean-Teacher-guided Iterative Data Refinement) for **self-supervised denoising of distributed acoustic sensing (DAS) data**, as presented in our paper *"Mean-teacher-guided iterative data refinement for self-supervised distributed acoustic sensing data denoising"* published in *[Journal Name, Year]*.

DAS records are often contaminated by strong random and coupling noise, and clean labels are rarely available. MTIDR builds on the Noisier2Noise-based iterative data refinement (IDR) method, which trains a network in two stages (warm-up and refinement) and progressively refines pseudo-labels produced by the network itself. In IDR the teacher that generates the pseudo-labels is a hard copy of the student, so the training target changes abruptly between epochs and errors can accumulate. MTIDR replaces the hard copy with a **teacher whose weights are an exponential moving average (EMA) of the student weights**, updated at every iteration with an **adaptive decay schedule**, and adds a **student–teacher consistency loss** computed with independent noise samples. No clean labels are needed. The repository also contains the IDR baseline used for comparison; both methods share the same network, data, and training schedule.

---

## Project structure

```text
MTIDR-DAS/
├── mtidr/                   # Source code (run the scripts from this folder)
│   ├── model.py             # Lightweight U-Net shared by the student and teacher
│   ├── trainer.py           # IDR and MTIDR trainers (EMA teacher, adaptive decay, consistency loss)
│   ├── dataset.py           # Training patches, noise samples and data augmentation
│   ├── msssim.py            # MS-SSIM loss
│   ├── config.py            # YAML configuration loading
│   ├── train.py             # Training script
│   └── predict.py           # Testing / inference script
├── configs/                 # One YAML file per experiment and method
├── datasets/                # Training and testing data (download from Zenodo)
├── models/                  # Pre-trained models (download from Zenodo)
├── figures/                 # Result figures shown in this README
├── logo/                    # Group logo image used in this repository
├── requirements.txt         # Required Python packages and versions
├── .gitignore               # Git ignore rules for data, models and outputs
└── README.md                # Project documentation
```

Main folders:

* :open_file_folder: **mtidr**: model, trainers, data loading, training and prediction scripts.
* :open_file_folder: **configs**: all hyper-parameters and data paths of each experiment.
* :open_file_folder: **datasets** / **models**: placeholders for the data and pre-trained models downloaded from Zenodo.

---

## Supplementary files & Dataset

The training/testing datasets and the pre-trained models are available on Zenodo:

* **Dataset & Pretrained Models (Zenodo):** [https://doi.org/10.5281/zenodo.25052925](https://doi.org/10.5281/zenodo.25052925)

Download `datasets.zip` and `models.zip` and unzip them in the repository root:

```bash
unzip datasets.zip
unzip models.zip
```

The folder structure is then

```text
datasets/
├── syn/
│   ├── train_random/            1575 training patches, random noise
│   ├── train_random_coupling/   1305 training patches, random and coupling noise
│   └── test.mat                 clean, noisy_random, noisy_random_coupling
└── real/
    ├── forge1/                  Utah FORGE record with strong signals
    │   ├── train/               782 training patches
    │   ├── noise.mat            noise record
    │   └── test.mat             noisy
    └── forge2/                  Utah FORGE record with weak signals
        ├── train/               782 training patches
        ├── noise.mat            noise record
        └── test.mat             noisy
models/
├── syn/
│   ├── random/                  IDR.pth  MTIDR.pth
│   └── random_coupling/         IDR.pth  MTIDR.pth
└── real/
    ├── forge1/                  IDR.pth  MTIDR.pth   trained on forge1
    └── forge2/                  IDR.pth  MTIDR.pth   forge1 models fine-tuned on forge2
```

* All data are MATLAB `.mat` files (time × trace). Training patches are 128 × 128 (key `noisy_block`); the synthetic patches also contain the noise sample used to build the noisier input (key `noise_block`).
* **Synthetic data** (`datasets/syn`): generated from the 2D SEAM Phase I model (1024 time samples at 4 ms, 384 traces at 10 m). The noise was extracted from a field DAS VSP record.
* **Utah FORGE data** (`datasets/real`): two DAS records from well 78B-32 of the Utah FORGE site (1200 samples at 0.5 ms, 850 channels at 1 m), one with strong signals (forge1) and one with weak signals (forge2), derived from the Utah FORGE DAS data on the DOE Geothermal Data Repository (CC BY 4.0) [TODO: GDR submission and citation]. `noise.mat` is a noise-only record from which noise patches are cropped at random during training.
* `IDR.pth` is the IDR model and `MTIDR.pth` is the MTIDR teacher at the end of training (the teacher is used for inference). The forge2 models are the forge1 models fine-tuned on the forge2 record for 100 epochs, with noise patches drawn from both FORGE noise records.
* The DAS VSP record used in the paper is subject to a confidentiality agreement and is not released.

---

## Getting started :space_invader: :robot:

### Main dependencies

The code has been tested with the following main libraries and versions:

* **Python**: `3.10`
* **PyTorch**: `2.2.1` (with CUDA)
* **NumPy**: `1.26.4`
* **SciPy**: `1.12.0`
* **PyYAML**: `6.0.1`
* **TensorBoard**: `2.12.1`

### Installation

Clone this repository and install the required Python packages listed in `requirements.txt`:

```bash
git clone https://github.com/RCCEG-APM/MTIDR-DAS.git
cd MTIDR-DAS
pip install -r requirements.txt
```

---

## Running the code :page_facing_up:

Each experiment is described by one YAML file in `configs/`, which contains the data paths and all hyper-parameters:

| Experiment | IDR | MTIDR |
|---|---|---|
| Synthetic, random noise | `syn_random_idr.yaml` | `syn_random_mtidr.yaml` |
| Synthetic, random and coupling noise | `syn_random_coupling_idr.yaml` | `syn_random_coupling_mtidr.yaml` |
| FORGE 1, strong signals | `forge1_idr.yaml` | `forge1_mtidr.yaml` |
| FORGE 2, weak signals (fine-tuning of the FORGE 1 model) | `forge2_idr.yaml` | `forge2_mtidr.yaml` |

All commands below are run from the `mtidr/` folder. Relative paths inside the configuration files are resolved with respect to the repository root.

### Training

```bash
cd mtidr
python train.py --config ../configs/forge1_mtidr.yaml
```

Outputs are written to `runs/<experiment>/`: checkpoints every `save_freq` epochs (`checkpoints/IDR_epochN.pth`, or `checkpoints/MTIDR_student_epochN.pth` and `checkpoints/MTIDR_teacher_epochN.pth`), the final model (`IDR.pth` or `MTIDR.pth`, the latter being the teacher), per-epoch losses (`epoch_losses.csv`), and TensorBoard logs.

The FORGE 2 configurations fine-tune a FORGE 1 model (`training.init_from`), so train FORGE 1 first or use the released FORGE 1 model.

### Testing / Inference

```bash
cd mtidr
# with the released pre-trained model
python predict.py --config ../configs/forge1_mtidr.yaml --pretrained

# with the model you trained
python predict.py --config ../configs/forge1_mtidr.yaml

# with intermediate checkpoints
python predict.py --config ../configs/forge1_mtidr.yaml --epochs 20 40 60 80 100

# apply the FORGE 1 model directly to the FORGE 2 record (no fine-tuning)
python predict.py --config ../configs/forge2_mtidr.yaml --checkpoint ../models/real/forge1/MTIDR.pth
```

The denoised records are saved to `runs/<experiment>/predictions/<model>/denoised.mat` under the same keys as in the test file. For the synthetic data, the SNR before and after denoising is printed.

### Main hyper-parameters

| | Synthetic | FORGE 1 | FORGE 2 (fine-tuning) |
|---|---|---|---|
| Epochs `K` / warm-up `K_w` | 500 / 100 | 400 / 100 | 100 / 0 |
| Batch size | 24 (random), 16 (random + coupling) | 16 | 16 |
| Noise level `α` | [1, 2] | [0.5, 1.0] | [0.5, 1.0] |
| Learning rate (AdamW) | 2e-4, ×0.8 at epochs 100, 200, 300 | same | 5e-5, constant |
| MS-SSIM weight `λ` | 0.2 | 0.2 | 0.2 |
| `β0` / `βmax` (MTIDR) | 0.99 / 0.999 | 0.90 / 0.99 | – / 0.99 |
| `w_max` (MTIDR) | 0.1 | 0.1 | 0.1 |

---

## Results

The figures below are obtained with the released pre-trained models (`predict.py --pretrained`).

### Synthetic data with random noise

<p align="center"><img src="figures/syn_random.png" width="900" alt="Synthetic data with random noise"></p>

### Synthetic data with random and coupling noise

<p align="center"><img src="figures/syn_random_coupling.png" width="900" alt="Synthetic data with random and coupling noise"></p>

MTIDR removes the coupling noise more completely and leaves smaller errors than IDR, particularly near the first arrivals.

| Noise | SNR (dB): Noisy / IDR / MTIDR | MAE: Noisy / IDR / MTIDR |
|---|---|---|
| Random | 14.22 / 30.32 / **33.10** | 6.80e-3 / 9.04e-4 / **6.66e-4** |
| Random and coupling | 8.93 / 30.15 / **32.08** | 9.10e-3 / 9.02e-4 / **7.31e-4** |

### Utah FORGE record with strong signals

<p align="center"><img src="figures/forge1.png" width="900" alt="Utah FORGE record with strong signals"></p>

Both methods suppress the random noise and the horizontal and vertical coherent noise. The noise removed by MTIDR contains less signal leakage near the strong events in the lower right. The window-based SNR increases from 10.44 dB for the noisy data to 30.61 dB for IDR and 32.49 dB for MTIDR.

---

## Reproducibility workflow

1. Clone this repository:

```bash
git clone https://github.com/RCCEG-APM/MTIDR-DAS.git
cd MTIDR-DAS
```

2. Install the required packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

3. Download `datasets.zip` and `models.zip` from [Zenodo](https://doi.org/10.5281/zenodo.25052925) and unzip them in the repository root.

4. Run `mtidr/predict.py --pretrained` with the configuration of an experiment to reproduce the reported results, or run `mtidr/train.py` to train the models from scratch.

---

## Hardware and environment

All experiments in the paper were conducted on a single **NVIDIA RTX 2080 Ti GPU (11 GB)**. Training uses about 3–4 GB of GPU memory and takes about 45–50 min for the synthetic examples and about 20–25 min for the FORGE examples; MTIDR needs only a few megabytes more memory and slightly more time than IDR.

Different hardware or software configurations may require minor adjustments. If your GPU memory is insufficient, reduce `training.batch_size` in the configuration file.

---

## Citation

If you find this code or paper useful in your research, please consider citing:

```bibtex
@article{[FirstAuthorLastName][Year]MTIDR,
  title={Mean-teacher-guided iterative data refinement for self-supervised distributed acoustic sensing data denoising},
  author={[Author1LastName, FirstName and Author2LastName, FirstName and CorrespondingAuthorLastName, FirstName]},
  journal={[Journal Full Name]},
  volume={[Volume]},
  pages={[Pages]},
  year={[Year]},
  publisher={[Publisher]}
}
```

If you use the IDR baseline, please also cite:

> Cheng, S., Z. Cheng, C. Jiang, W. Mao, and Q. Zhang, 2024, An effective self-supervised learning method for attenuating various types of seismic noise: Geophysics, 89, no. 6, V589–V604.

---

## License

The code is released under the MIT License; see the `LICENSE` file. The datasets and pre-trained models on Zenodo are released under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.
