<!-- =====================================================================
【RCCEG-APM 课题组代码发布模板使用说明】（正式发布前请删除此注释块）
1. 请将文中所有 [方括号] 内的占位符替换为你的论文、作者及代码实际信息。
2. 请将仓库中的 `method_name/` 文件夹重命名为你的具体算法/模型英文简称（如 `diff_separation/`），所有源代码文件直接放在该目录下，无需再建子文件夹。
3. 请将训练与测试数据放入 `dataset/` 文件夹（大体积数据请通过 Zenodo 等网盘提供下载链接，勿直接推送到 GitHub）。
4. 如需更新课题组 Logo，请直接替换 `logo/logo.jpg` 文件。
===================================================================== -->

<p align="center">
  <img src="logo/logo.png" width="320" alt="RCCEG-APM Logo">
</p>

<div align="center">

<h1><strong>[Paper Title / 请填写论文英文全称]</strong></h1>

<h4>[Author 1 Name]<sup>1,2</sup>, [Author 2 Name]<sup>1,2</sup>, and [Corresponding Author Name]<sup>1,2</sup></h4>

<h4><em>1. Research Center of Computational and Exploration Geophysics, Innovation Academy for Precision Measurement Science and Technology, Chinese Academy of Sciences, Wuhan 430077, China</em></h4>

<h4><em>2. State Key Laboratory of Precision Geodesy, Wuhan 430077, China</em></h4>

<p><em>Corresponding author: [Corresponding Author Name] (<a href="mailto:[author@apm.ac.cn]">[author@apm.ac.cn]</a>)</em></p>

</div>

---

## Overview

<!-- 填写指引：用 1~2 段简洁的英文介绍本论文解决的地球物理问题、提出的核心方法以及主要创新点。 -->
This repository provides the official implementation of **[Method Abbreviation / 请填写方法英文简称]** for **[Task Description / 请填写解决的地球物理任务，如 seismic wavefield separation / full-waveform inversion]**, as presented in our paper *"[Paper Title / 请填写论文英文全称]"* published in *[Journal or Conference Name, Year / 请填写期刊或会议名称及年份]*.

[在此处补充 2~3 句话说明方法原理与核心优势。例如：The proposed framework integrates ... to achieve high-resolution and physically consistent results on synthetic and field seismic datasets.]

---

## Project structure

<!-- 填写指引：将 [method_name] 替换为重命名后的实际文件夹名称，并列出该文件夹内的主要代码文件 -->
This repository is organized as follows:

```text
[Repository-Name]/
├── [method_name]/           # Core source code directory (请重命名为具体算法名，所有代码文件直接放在此目录下)
│   ├── models.py            # Network architecture / core algorithm implementation
│   ├── train.py             # Training script
│   └── test.py              # Testing / inference / evaluation script
├── dataset/                 # Placeholder directory for training and testing datasets
├── logo/                    # Group logo image used in this repository
├── requirements.txt         # Required Python packages and versions
├── .gitignore               # Git ignore rules for large seismic data and model checkpoints
└── README.md                # Project documentation
```

Main folders:

* :open_file_folder: **[method_name]**: Source code directory containing the model definitions, training, and testing scripts (请替换为实际文件夹名与说明).
* :open_file_folder: **dataset**: Directory for storing training and testing datasets.
* :open_file_folder: **logo**: Logo image used in this repository.

---

## Supplementary files & Dataset

<!-- 填写指引：若论文涉及公开数据集或预训练模型权重，建议上传至 Zenodo / Google Drive / 百度网盘，并在此填写下载链接与文件说明；若无外部文件，可精简此部分。 -->
To ensure reproducibility, the training/testing datasets and pretrained model checkpoints can be downloaded from:

* **Dataset & Pretrained Models (Zenodo / Cloud Link):** `[https://doi.org/10.5281/zenodo.xxxxxxx]`

After downloading and extracting the dataset, please place the files inside the `dataset/` directory:

```text
dataset/
├── train/                   # Training dataset files (e.g., .npy, .segy, .h5)
└── test/                    # Testing dataset files
```

---

## Getting started :space_invader: :robot:

### Main dependencies

<!-- 填写指引：请根据你实际开发与测试通过的软件环境，修改下方主要依赖库及版本号 -->
The code has been tested with the following main libraries and versions:

* **Python**: `3.10`
* **PyTorch**: `>= 2.0.0` (with CUDA `11.8` / `12.1`)
* **NumPy**: `>= 1.24.0`
* **SciPy**: `>= 1.10.0`
* **Matplotlib**: `>= 3.7.0`
* **h5py**: `>= 3.8.0`
* **segyio**: `>= 1.9.12` *(Optional, for SEG-Y seismic data I/O)*

### Installation

Clone this repository and install the required Python packages listed in `requirements.txt`:

```bash
git clone https://github.com/RCCEG-APM/[Repository-Name].git
cd [Repository-Name]
pip install -r requirements.txt
```

---

## Running the code :page_facing_up:

<!-- 填写指引：请给出清晰可复现的训练与测试命令行示例及常用参数说明 -->

### Training

To train the model on the training dataset, run:

```bash
cd [method_name]
python train.py --data_dir ../dataset/train --save_dir ./checkpoints --epochs 200 --batch_size 16
```

### Testing / Inference

To evaluate the trained model or perform inference on the testing dataset, run:

```bash
cd [method_name]
python test.py --data_dir ../dataset/test --ckpt_path ./checkpoints/model_best.pth --output_dir ./results
```

---

## Reproducibility workflow

A typical workflow for reproducing the reported results is:

1. Clone this repository:

```bash
git clone https://github.com/RCCEG-APM/[Repository-Name].git
cd [Repository-Name]
```

2. Install the required packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

3. Download the dataset (and pretrained checkpoints, if applicable) and place them into the `dataset/` folder.

4. Run `train.py` to train the model from scratch, or directly run `test.py` with the pretrained checkpoint to reproduce the numerical results.

---

## Hardware and environment

<!-- 填写指引：说明实验所用的 CPU/GPU 硬件配置，提示显存不足时如何调整 batch_size 等参数 -->
All experiments were conducted on a workstation equipped with an **[CPU Model, e.g., Intel(R) Xeon(R) CPU]** and an **[GPU Model, e.g., NVIDIA A100 / RTX 4090 GPU]**.

Different hardware or software configurations may require minor adjustments. If your GPU memory is insufficient for the default training configuration, please reduce the `batch_size` argument in `[method_name]/train.py`.

---

## Citation

If you find this code or paper useful in your research, please consider citing:

```bibtex
@article{[FirstAuthorLastName][Year][Keyword],
  title={[Paper Title / 请填写论文英文全称]},
  author={[Author1LastName, FirstName and Author2LastName, FirstName and CorrespondingAuthorLastName, FirstName]},
  journal={[Journal Full Name / 请填写期刊英文全称]},
  volume={[Volume]},
  pages={[Pages]},
  year={[Year]},
  publisher={[Publisher]}
}
```

---

## License

Please refer to the `LICENSE` file in this repository for usage terms.
