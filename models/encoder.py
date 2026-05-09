from typing import Tuple

import torch
from torch import nn

from .blocks import ConvBNAct, ResidualBlock


class SharedEncoder(nn.Module):
    """Shared encoder that extracts multi-scale features from RGB polarization input."""

    def __init__(self, in_channels: int = 9) -> None:
        super().__init__()

        # c1: [B, 32, H, W]
        self.stage1 = nn.Sequential(
            ConvBNAct(in_channels, 32, kernel_size=3, stride=1),
            ResidualBlock(32, 32),
        )

        # c2: [B, 64, H/2, W/2]
        self.stage2 = nn.Sequential(
            ConvBNAct(32, 64, kernel_size=3, stride=2),
            ResidualBlock(64, 64),
        )

        # c3: [B, 128, H/4, W/4]
        self.stage3 = nn.Sequential(
            ConvBNAct(64, 128, kernel_size=3, stride=2),
            ResidualBlock(128, 128),
        )

        # c4: [B, 256, H/8, W/8]
        self.stage4 = nn.Sequential(
            ConvBNAct(128, 256, kernel_size=3, stride=2),
            ResidualBlock(256, 256),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, 9, H, W]

        Returns:
            c1: [B, 32, H, W]
            c2: [B, 64, H/2, W/2]
            c3: [B, 128, H/4, W/4]
            c4: [B, 256, H/8, W/8]
        """
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        return c1, c2, c3, c4


__all__ = ["SharedEncoder"]
