# Datasets

Download `datasets.zip` from Zenodo ([10.5281/zenodo.25052925](https://doi.org/10.5281/zenodo.25052925))
and unzip it in the repository root (`unzip datasets.zip`). This folder then contains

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
```

All files are MATLAB `.mat` files (time × trace):

* `train*/dataN.mat`: 128 × 128 patches of the noisy data (key `noisy_block`). The synthetic
  patches also contain the noise sample used to build the noisier input (key `noise_block`). The
  FORGE patches are cut from the test record with a stride of 32 samples in both directions.
* `syn/test.mat`: clean record (`clean`) and noisy records (`noisy_random`,
  `noisy_random_coupling`), 1024 × 384, 4 ms sampling, 10 m trace spacing.
* `real/forge*/test.mat`: FORGE record (`noisy`), 1200 × 850, 0.5 ms sampling, 1 m channel spacing.
* `real/forge*/noise.mat`: noise record (`noise`) from which noise patches are cropped at random
  during training.

The data files are not tracked by git.
