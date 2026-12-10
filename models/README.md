# Pre-trained models

Download `models.zip` from Zenodo ([10.5281/zenodo.25052925](https://doi.org/10.5281/zenodo.25052925))
and unzip it in the repository root (`unzip models.zip`). This folder then contains

```text
models/
├── syn/
│   ├── random/                  IDR.pth  MTIDR.pth
│   └── random_coupling/         IDR.pth  MTIDR.pth
└── real/
    ├── forge1/                  IDR.pth  MTIDR.pth   trained on forge1
    └── forge2/                  IDR.pth  MTIDR.pth   forge1 models fine-tuned on forge2
```

`IDR.pth` is the IDR model and `MTIDR.pth` is the MTIDR teacher model at the end of training (the
teacher is used for inference). Each file is a PyTorch `state_dict` of the U-Net in `mtidr/model.py`.

The model files are not tracked by git.
