from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ASPP, ConvBNAct, EdgeBranch, UpBlock


class PObjHead(nn.Module):
    """structure-aware object reflection parameter head"""

    def __init__(self) -> None:
        super().__init__()

        self.up43 = UpBlock(in_channels=256, skip_channels=128, out_channels=128)
        self.up32 = UpBlock(in_channels=128, skip_channels=64, out_channels=64)
        self.up21 = UpBlock(in_channels=64, skip_channels=32, out_channels=32)

        self.refine = nn.Sequential(
            ConvBNAct(32, 32, kernel_size=3),
            ConvBNAct(32, 32, kernel_size=3),
        )
        self.predict = nn.Conv2d(32, 1, kernel_size=1, bias=True)
        self.edge_branch = EdgeBranch(in_channels=32, hidden_channels=32, out_channels=1)

    def forward(
        self,
        c1: torch.Tensor,
        c2: torch.Tensor,
        c3: torch.Tensor,
        c4: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            c1: [B, 32, H, W]
            c2: [B, 64, H/2, W/2]
            c3: [B, 128, H/4, W/4]
            c4: [B, 256, H/8, W/8]

        Returns:
            z_obj: [B, 1, H, W]
            edge:  [B, 1, H, W]
        """
        d3 = self.up43(c4, c3)
        d2 = self.up32(d3, c2)
        d1 = self.up21(d2, c1)

        fused = self.refine(d1)
        z_obj = self.predict(fused)
        edge = self.edge_branch(fused)
        return z_obj, edge


class PScatHead(nn.Module):
    """smooth scattering field parameter head"""

    def __init__(self, mid_channels: int = 64) -> None:
        super().__init__()

        self.aspp = ASPP(in_channels=256, out_channels=mid_channels)

        self.lateral_c3 = ConvBNAct(128, mid_channels, kernel_size=1, padding=0)
        self.lateral_c2 = ConvBNAct(64, mid_channels, kernel_size=1, padding=0)

        self.smooth_c3 = ConvBNAct(mid_channels, mid_channels, kernel_size=3)
        self.smooth_c2 = ConvBNAct(mid_channels, mid_channels, kernel_size=3)

        self.refine = nn.Sequential(
            ConvBNAct(mid_channels, mid_channels, kernel_size=3),
            ConvBNAct(mid_channels, mid_channels, kernel_size=3),
        )
        self.predict = nn.Conv2d(mid_channels, 1, kernel_size=1, bias=True)

    def forward(
        self,
        c2: torch.Tensor,
        c3: torch.Tensor,
        c4: torch.Tensor,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            c2: [B, 64, H/2, W/2]
            c3: [B, 128, H/4, W/4]
            c4: [B, 256, H/8, W/8]
            output_size: (H, W)

        Returns:
            z_gap: [B, 1, H, W]
        """
        p4 = self.aspp(c4)

        p3 = F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p3 = p3 + self.lateral_c3(c3)
        p3 = self.smooth_c3(p3)

        p2 = F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = p2 + self.lateral_c2(c2)
        p2 = self.smooth_c2(p2)

        p2 = self.refine(p2)
        z_gap = self.predict(p2)
        z_gap = F.interpolate(z_gap, size=output_size, mode="bilinear", align_corners=False)
        return z_gap


__all__ = ["PObjHead", "PScatHead"]
