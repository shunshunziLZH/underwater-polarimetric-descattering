from typing import Tuple

import torch
from torch import nn

from .blocks import ConvBNAct, ResidualBlock


class RefineHead(nn.Module):
    """Lightweight residual refinement head for the RGB physical reconstruction."""

    def __init__(
        self,
        in_channels: int = 15,
        out_channels: int = 3,
        hidden_channels: int = 48,
        num_res_blocks: int = 3,
        residual_scale: float = 0.3,
        clamp_output: bool = False,
    ) -> None:
        super().__init__()

        if num_res_blocks <= 0:
            raise ValueError("num_res_blocks must be a positive integer.")

        self.residual_scale = residual_scale
        self.clamp_output = clamp_output

        self.stem = ConvBNAct(in_channels, hidden_channels, kernel_size=3)
        self.body = nn.Sequential(
            *[ResidualBlock(hidden_channels, hidden_channels) for _ in range(num_res_blocks)]
        )
        self.residual_head = nn.Sequential(
            ConvBNAct(hidden_channels, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=True),
        )
        self.gate_head = nn.Sequential(
            ConvBNAct(hidden_channels, hidden_channels, kernel_size=3),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

    def forward(
        self,
        t_phy: torch.Tensor,
        x: torch.Tensor,
        p_obj: torch.Tensor,
        p_scat: torch.Tensor,
        gap: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            t_phy: [B, 3, H, W]
            x: [B, 9, H, W]
            p_obj: [B, 1, H, W]
            p_scat: [B, 1, H, W]
            gap: [B, 1, H, W]

        Returns:
            t_final: [B, 3, H, W]
            residual: [B, 3, H, W]
            gate: [B, 1, H, W]
        """
        if x.ndim != 4 or x.shape[1] != 9:
            raise ValueError("RefineHead expects x with shape [B, 9, H, W].")

        if t_phy.ndim != 4 or t_phy.shape[1] != 3:
            raise ValueError("RefineHead expects t_phy with shape [B, 3, H, W].")

        if p_obj.ndim != 4 or p_obj.shape[1] != 1:
            raise ValueError("RefineHead expects p_obj with shape [B, 1, H, W].")

        if p_scat.ndim != 4 or p_scat.shape[1] != 1:
            raise ValueError("RefineHead expects p_scat with shape [B, 1, H, W].")

        if gap.ndim != 4 or gap.shape[1] != 1:
            raise ValueError("RefineHead expects gap with shape [B, 1, H, W].")

        same_batch = (
            t_phy.shape[0] == x.shape[0] == p_obj.shape[0] == p_scat.shape[0] == gap.shape[0]
        )
        same_spatial = (
            t_phy.shape[-2:]
            == x.shape[-2:]
            == p_obj.shape[-2:]
            == p_scat.shape[-2:]
            == gap.shape[-2:]
        )
        if not (same_batch and same_spatial):
            raise ValueError("All RefineHead inputs must share the same batch and spatial size.")

        # 15 channels after concatenation: [t_phy(3), x(9), p_obj(1), p_scat(1), gap(1)].
        fused_input = torch.cat([t_phy, x, p_obj, p_scat, gap], dim=1)

        features = self.stem(fused_input)
        features = self.body(features)

        # Keep the raw residual bounded and let the gate decide where refinement should act.
        raw_residual = torch.tanh(self.residual_head(features))
        gate = torch.sigmoid(self.gate_head(features))
        residual = gate * raw_residual

        t_final = t_phy + self.residual_scale * residual
        if self.clamp_output:
            t_final = torch.clamp(t_final, min=0.0, max=1.0)

        return t_final, residual, gate


__all__ = ["RefineHead"]
