# Dataset Directory

<!-- 填写指引：请在此说明训练与测试数据的文件命名规范、数据维度、格式（如 .npy / .segy / .h5）及存放路径 -->
This folder is used to store the training and testing datasets.

Recommended structure:
```text
dataset/
├── train/    # Training data files
└── test/     # Testing data files
```

> **Note:** Large seismic data files (e.g., `.npy`, `.segy`, `.h5`, `.mat`) are ignored by `.gitignore` to keep the repository lightweight. Please provide a Zenodo or cloud storage link in the main `README.md` if sharing large datasets.
