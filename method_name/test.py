"""
【填写指引】
模型测试 / 推理入口脚本（直接放置在重命名后的 `[method_name]/` 目录下）。
请在此编写加载预训练权重、在测试集上进行推理预测并保存可视化/数值结果的逻辑。
"""

import argparse
import os
import torch
from models import ExampleNet


def parse_args():
    parser = argparse.ArgumentParser(description="Testing/Inference script for [Method Name]")
    parser.add_argument("--data_dir", type=str, default="../dataset/test", help="Path to testing dataset")
    parser.add_argument("--ckpt_path", type=str, default="./checkpoints/model_best.pth", help="Path to trained checkpoint")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save inference results")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ExampleNet().to(device)
    print(f"Loaded model on {device}. Testing data directory: {args.data_dir}")
    # TODO: Load checkpoint from args.ckpt_path and run inference on test data.


if __name__ == "__main__":
    main()
