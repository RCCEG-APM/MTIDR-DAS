"""
【填写指引】
模型训练入口脚本（直接放置在重命名后的 `[method_name]/` 目录下）。
请在此编写数据读取、模型训练与权重保存逻辑，并确保命令行参数与 `README.md` 中的示例保持一致。
"""

import argparse
import os
import torch
from models import ExampleNet


def parse_args():
    parser = argparse.ArgumentParser(description="Training script for [Method Name]")
    parser.add_argument("--data_dir", type=str, default="../dataset/train", help="Path to training dataset")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ExampleNet().to(device)
    print(f"Initialized model on {device}. Data directory: {args.data_dir}")
    # TODO: Add dataset loader, loss function, optimizer, and training loop here.


if __name__ == "__main__":
    main()
