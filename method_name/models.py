"""
【填写指引】
1. 请将外层文件夹 `method_name/` 重命名为你的具体算法/模型名称（例如 `diff_separation/`）。
2. 所有核心源代码文件（如网络模型、数据集加载、损失函数、训练与测试脚本等）均直接放在该目录下，无需建立子文件夹。
3. 请在此文件中编写你的网络结构或核心地球物理算法模块，并替换本示例占位代码。
"""

import torch
import torch.nn as nn


class ExampleNet(nn.Module):
    """Placeholder network architecture. Replace with your own model."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
