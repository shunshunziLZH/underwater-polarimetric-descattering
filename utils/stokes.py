import math
from typing import Tuple

import torch


def split_rgb_polar(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split the RGB polarization input into three angle groups.

    Args:
        x: [B, 9, H, W]
           x[:, 0:3] = I0_rgb
           x[:, 3:6] = I60_rgb
           x[:, 6:9] = I120_rgb

    Returns:
        i0_rgb: [B, 3, H, W]
        i60_rgb: [B, 3, H, W]
        i120_rgb: [B, 3, H, W]
    """
    if x.ndim != 4 or x.shape[1] != 9:
        raise ValueError("split_rgb_polar expects x with shape [B, 9, H, W].")

    i0_rgb = x[:, 0:3, :, :]
    i60_rgb = x[:, 3:6, :, :]
    i120_rgb = x[:, 6:9, :, :]
    return i0_rgb, i60_rgb, i120_rgb


def compute_stokes(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute RGB Stokes parameters from three-angle RGB polarization images.

    Args:
        x: [B, 9, H, W]
           x[:, 0:3] = I0_rgb
           x[:, 3:6] = I60_rgb
           x[:, 6:9] = I120_rgb

    Returns:
        s0_rgb: [B, 3, H, W]
        s1_rgb: [B, 3, H, W]
        s2_rgb: [B, 3, H, W]
    """
    i0_rgb, i60_rgb, i120_rgb = split_rgb_polar(x)

    s0_rgb = (2.0 / 3.0) * (i0_rgb + i60_rgb + i120_rgb)
    s1_rgb = (2.0 / 3.0) * (2.0 * i0_rgb - i60_rgb - i120_rgb)
    s2_rgb = (2.0 / math.sqrt(3.0)) * (i60_rgb - i120_rgb)
    return s0_rgb, s1_rgb, s2_rgb


def compute_imin_imax(
    x: torch.Tensor,
    eps: float = 1e-6,
    num_alpha_steps: int = 180,
    dolp_max: float = 0.95,
    ratio_max: float = 40.0,
):
    if num_alpha_steps <= 0:
        raise ValueError("num_alpha_steps must be a positive integer.")

    s0_rgb, s1_rgb, s2_rgb = compute_stokes(x)

    s0_safe = torch.clamp(s0_rgb, min=eps)

    amplitude_rgb = torch.sqrt(s1_rgb * s1_rgb + s2_rgb * s2_rgb + eps)
    dolp_raw = amplitude_rgb / s0_safe
    dolp = torch.clamp(dolp_raw, min=0.0, max=dolp_max)

    alpha_candidates = torch.linspace(
        0.0,
        math.pi,
        steps=num_alpha_steps + 1,
        device=x.device,
        dtype=x.dtype,
    )[:-1]

    cos_term = torch.cos(2.0 * alpha_candidates).view(1, num_alpha_steps, 1, 1, 1)
    sin_term = torch.sin(2.0 * alpha_candidates).view(1, num_alpha_steps, 1, 1, 1)

    i_alpha_rgb = 0.5 * (
        s0_rgb.unsqueeze(1)
        + s1_rgb.unsqueeze(1) * cos_term
        + s2_rgb.unsqueeze(1) * sin_term
    )

    i_alpha_gray = i_alpha_rgb.mean(dim=2)
    mean_intensity = i_alpha_gray.mean(dim=(2, 3))

    alpha_index = torch.argmin(mean_intensity, dim=1)
    alpha_min = alpha_candidates[alpha_index]

    alpha_map = alpha_min.view(-1, 1, 1, 1)
    i_min = 0.5 * (
        s0_rgb
        + s1_rgb * torch.cos(2.0 * alpha_map)
        + s2_rgb * torch.sin(2.0 * alpha_map)
    )

    i_min = torch.clamp(i_min, min=0.0)

    ratio = (1.0 + dolp) / (1.0 - dolp + eps)
    ratio = torch.clamp(ratio, max=ratio_max)

    i_max = ratio * i_min

    return i_min, i_max, dolp, alpha_min


__all__ = ["split_rgb_polar", "compute_stokes", "compute_imin_imax"]
