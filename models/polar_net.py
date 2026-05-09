from typing import Dict

import torch
from torch import nn

from utils.stokes import compute_imin_imax

from .encoder import SharedEncoder
from .heads import PObjHead, PScatHead
from .physics import PhysicsReconstruction, PolarParamConstrainer
from .refine import RefineHead


class StructureScatteringPolarNet(nn.Module):
    """RGB polarization version of the structure-scattering reconstruction network."""

    def __init__(
        self,
        in_channels: int = 9,
        delta: float = 0.03,
        eps: float = 1e-6,
        residual_scale: float = 0.1,
        num_alpha_steps: int = 180,
        clamp_phy_output: bool = False,
        clamp_final_output: bool = False,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.eps = eps
        self.num_alpha_steps = num_alpha_steps

        self.encoder = SharedEncoder(in_channels=in_channels)
        self.p_obj_head = PObjHead()
        self.p_scat_head = PScatHead()
        self.param_constrainer = PolarParamConstrainer(delta=delta)
        self.physics = PhysicsReconstruction(
            delta=delta,
            eps=eps,
            clamp_output=clamp_phy_output,
        )
        self.refine_head = RefineHead(
            in_channels=15,
            out_channels=3,
            hidden_channels=48,
            num_res_blocks=3,
            residual_scale=residual_scale,
            clamp_output=clamp_final_output,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: [B, 9, H, W]

        Returns:
            t_final: [B, 3, H, W]
            t_phy: [B, 3, H, W]
            p_obj: [B, 1, H, W]
            p_scat: [B, 1, H, W]
            gap: [B, 1, H, W]
            p1: [B, 1, H, W]
            p2: [B, 1, H, W]
            edge: [B, 1, H, W]
            residual: [B, 3, H, W]
            gate: [B, 1, H, W]
            i_min: [B, 3, H, W]
            i_max: [B, 3, H, W]
            dolp: [B, 3, H, W]
            alpha_min: [B]
        """
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"StructureScatteringPolarNet expects x with shape [B, {self.in_channels}, H, W]."
            )

        c1, c2, c3, c4 = self.encoder(x)

        output_size = x.shape[-2:]
        z_obj, edge = self.p_obj_head(c1, c2, c3, c4)
        z_gap = self.p_scat_head(c2, c3, c4, output_size=output_size)

        p_obj, p_scat, gap = self.param_constrainer(z_obj, z_gap)

        i_min, i_max, dolp, alpha_min = compute_imin_imax(
            x,
            eps=self.eps,
            num_alpha_steps=self.num_alpha_steps,
        )

        t_phy, p1, p2 = self.physics(i_min, i_max, p_obj, p_scat)
        t_final, residual, gate = self.refine_head(t_phy, x, p_obj, p_scat, gap)

        return {
            "t_final": t_final,
            "t_phy": t_phy,
            "p_obj": p_obj,
            "p_scat": p_scat,
            "gap": gap,
            "p1": p1,
            "p2": p2,
            "edge": edge,
            "residual": residual,
            "gate": gate,
            "i_min": i_min,
            "i_max": i_max,
            "dolp": dolp,
            "alpha_min": alpha_min,
        }


__all__ = ["StructureScatteringPolarNet"]
