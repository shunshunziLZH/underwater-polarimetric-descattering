from typing import Tuple

import torch
from torch import nn


class PolarParamConstrainer(nn.Module):
    """Convert network logits into physically valid single-channel polarization fields."""

    def __init__(self, delta: float = 0.03) -> None:
        super().__init__()
        self.delta = delta

    def forward(
        self,
        z_obj: torch.Tensor,
        z_gap: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_obj: [B, 1, H, W]
            z_gap: [B, 1, H, W]

        Returns:
            p_obj: [B, 1, H, W]
            p_scat: [B, 1, H, W]
            gap: [B, 1, H, W]
        """
        if z_obj.shape != z_gap.shape:
            raise ValueError("z_obj and z_gap must have the same shape.")

        p_obj = (1.0 - self.delta) * torch.sigmoid(z_obj)
        gap_factor = torch.sigmoid(z_gap)
        gap = self.delta + (1.0 - p_obj - self.delta) * gap_factor
        p_scat = p_obj + gap
        return p_obj, p_scat, gap


class PhysicsReconstruction(nn.Module):
    """Reconstruct RGB transmission from RGB i_min/i_max and single-channel parameters."""

    def __init__(
        self,
        delta: float = 0.03,
        eps: float = 1e-6,
        clamp_output: bool = False,
    ) -> None:
        super().__init__()
        self.delta = delta
        self.eps = eps
        self.clamp_output = clamp_output

    def forward(
        self,
        i_min: torch.Tensor,
        i_max: torch.Tensor,
        p_obj: torch.Tensor,
        p_scat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            i_min: [B, 3, H, W]
            i_max: [B, 3, H, W]
            p_obj: [B, 1, H, W]
            p_scat: [B, 1, H, W]

        Returns:
            t_phy: [B, 3, H, W]
            p1: [B, 1, H, W]
            p2: [B, 1, H, W]
        """
        if i_min.ndim != 4 or i_max.ndim != 4 or p_obj.ndim != 4 or p_scat.ndim != 4:
            raise ValueError("PhysicsReconstruction expects 4D tensors.")

        if i_min.shape != i_max.shape:
            raise ValueError("i_min and i_max must have the same shape.")

        if i_min.shape[1] != 3:
            raise ValueError("i_min and i_max must have shape [B, 3, H, W].")

        if p_obj.shape[1] != 1 or p_scat.shape[1] != 1:
            raise ValueError("p_obj and p_scat must have shape [B, 1, H, W].")

        same_batch = i_min.shape[0] == p_obj.shape[0] == p_scat.shape[0]
        same_spatial = i_min.shape[-2:] == p_obj.shape[-2:] == p_scat.shape[-2:]
        if not (same_batch and same_spatial):
            raise ValueError("All PhysicsReconstruction inputs must share batch and spatial size.")

        p_scat = torch.maximum(
            p_scat,
            p_obj + torch.full_like(p_obj, self.delta),
        )

        denom = p_scat - p_obj + self.eps
        p1 = (1.0 + p_scat) / denom
        p2 = (1.0 - p_scat) / denom
        t_phy = i_min * p1 - i_max * p2

        if self.clamp_output:
            t_phy = torch.clamp(t_phy, min=0.0, max=1.0)

        return t_phy, p1, p2


__all__ = ["PolarParamConstrainer", "PhysicsReconstruction"]
