from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F


class ConvBNAct(nn.Module):
    """基础卷积模块：卷积 + 归一化 + 激活。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        use_norm: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()

        if padding is None:
            padding = ((kernel_size - 1) // 2) * dilation

        bias = not use_norm
        layers = [
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
            )
        ]

        if use_norm:
            layers.append(nn.BatchNorm2d(out_channels))

        if use_act:
            layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, H, W]
        # y: [B, C_out, H_out, W_out]
        return self.block(x)


class ResidualBlock(nn.Module):
    """轻量残差块，默认保持空间分辨率不变。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        stride: int = 1,
    ) -> None:
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.conv1 = ConvBNAct(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
        )
        self.conv2 = ConvBNAct(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            use_act=False,
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = ConvBNAct(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                use_act=False,
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, H, W]
        # y: [B, C_out, H/stride, W/stride]
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        return self.act(out)


class UpBlock(nn.Module):
    """U-Net 风格上采样块，支持与浅层特征拼接。"""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        fusion_channels = in_channels + skip_channels
        self.fuse = nn.Sequential(
            ConvBNAct(fusion_channels, out_channels, kernel_size=3),
            ConvBNAct(out_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # x:    [B, C_high, H/2, W/2]
        # skip: [B, C_skip, H,   W]
        # y:    [B, C_out,  H,   W]
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class ASPP(nn.Module):
    """用于提取多尺度上下文的 ASPP 模块。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilations: Sequence[int] = (1, 6, 12, 18),
    ) -> None:
        super().__init__()

        branches = []
        for dilation in dilations:
            if dilation == 1:
                branch = ConvBNAct(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    padding=0,
                )
            else:
                branch = ConvBNAct(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    dilation=dilation,
                )
            branches.append(branch)
        self.branches = nn.ModuleList(branches)

        # 全局池化分支只做一个 1x1 卷积，避免在 1x1 特征图上使用 BatchNorm。
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

        total_channels = out_channels * (len(dilations) + 1)
        self.project = ConvBNAct(
            in_channels=total_channels,
            out_channels=out_channels,
            kernel_size=1,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, H, W]
        # y: [B, C_out, H, W]
        outputs = [branch(x) for branch in self.branches]

        pooled = self.image_pool(x)
        pooled = F.interpolate(pooled, size=x.shape[-2:], mode="bilinear", align_corners=False)
        outputs.append(pooled)

        x = torch.cat(outputs, dim=1)
        return self.project(x)


class EdgeBranch(nn.Module):
    """边缘分支：从高分辨率特征中预测单通道边缘图。"""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        out_channels: int = 1,
    ) -> None:
        super().__init__()

        self.features = nn.Sequential(
            ConvBNAct(in_channels, hidden_channels, kernel_size=3),
            ResidualBlock(hidden_channels, hidden_channels),
            ConvBNAct(hidden_channels, hidden_channels, kernel_size=3),
        )
        self.predict = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x:    [B, C_in, H, W]
        # edge: [B, 1,    H, W]
        x = self.features(x)
        return self.predict(x)


__all__ = [
    "ConvBNAct",
    "ResidualBlock",
    "UpBlock",
    "ASPP",
    "EdgeBranch",
]
