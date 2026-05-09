from typing import Dict, List, Tuple

import torch
from torch.nn import functional as F


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute average PSNR for a batch of RGB images in [0, 1].

    Args:
        pred: [B, 3, H, W]
        target: [B, 3, H, W]

    Returns:
        psnr_value: scalar tensor
    """
    if pred.shape != target.shape:
        raise ValueError("compute_psnr expects pred and target with the same shape.")

    mse = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / (mse + eps))
    return psnr.mean()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute average SSIM for a batch of RGB images.

    Args:
        pred: [B, 3, H, W]
        target: [B, 3, H, W]

    Returns:
        ssim_value: scalar tensor
    """
    if pred.shape != target.shape:
        raise ValueError("compute_ssim expects pred and target with the same shape.")

    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    kernel_size = 11
    padding = kernel_size // 2

    mu_pred = F.avg_pool2d(pred, kernel_size=kernel_size, stride=1, padding=padding)
    mu_target = F.avg_pool2d(target, kernel_size=kernel_size, stride=1, padding=padding)

    mu_pred_sq = mu_pred * mu_pred
    mu_target_sq = mu_target * mu_target
    mu_pred_target = mu_pred * mu_target

    sigma_pred_sq = F.avg_pool2d(pred * pred, kernel_size=kernel_size, stride=1, padding=padding) - mu_pred_sq
    sigma_target_sq = (
        F.avg_pool2d(target * target, kernel_size=kernel_size, stride=1, padding=padding)
        - mu_target_sq
    )
    sigma_pred_target = (
        F.avg_pool2d(pred * target, kernel_size=kernel_size, stride=1, padding=padding)
        - mu_pred_target
    )

    numerator = (2.0 * mu_pred_target + c1) * (2.0 * sigma_pred_target + c2)
    denominator = (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2)
    ssim_map = numerator / (denominator + 1e-8)
    return ssim_map.mean()


def compute_image_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """
    Compute PSNR and SSIM as Python floats.
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    psnr_value = compute_psnr(pred, target).item()
    ssim_value = compute_ssim(pred, target).item()
    return {
        "psnr": psnr_value,
        "ssim": ssim_value,
    }


def build_sliding_positions(full_size: int, tile_size: int, tile_overlap: int) -> List[int]:
    """
    Build sliding-window start positions for one spatial dimension.
    """
    if tile_size <= tile_overlap:
        raise ValueError("tile_size must be larger than tile_overlap.")

    if full_size <= tile_size:
        return [0]

    stride = tile_size - tile_overlap
    positions = list(range(0, full_size - tile_size + 1, stride))
    last_position = full_size - tile_size
    if positions[-1] != last_position:
        positions.append(last_position)
    return positions


@torch.no_grad()
def sliding_window_inference(
    model: torch.nn.Module,
    input_x: torch.Tensor,
    tile_size: int,
    tile_overlap: int,
    amp_enabled: bool,
) -> Dict[str, torch.Tensor]:
    """
    Run tiled inference for one full-resolution RGB polarization sample.

    Args:
        model: reconstruction model
        input_x: [1, 9, H, W]
        tile_size: tile size for both height and width
        tile_overlap: overlap between neighboring tiles
        amp_enabled: whether to enable autocast on CUDA

    Returns:
        stitched_outputs:
            t_final: [1, 3, H, W]
            t_phy: [1, 3, H, W]
    """
    if input_x.ndim != 4 or input_x.shape[0] != 1 or input_x.shape[1] != 9:
        raise ValueError("sliding_window_inference expects input_x with shape [1, 9, H, W].")

    _, _, height, width = input_x.shape
    device = input_x.device

    output_keys = ("t_final", "t_phy", "p_obj", "p_scat", "gap", "gate")
    accum_outputs: Dict[str, torch.Tensor] = {}
    accum_count = torch.zeros((1, 1, height, width), device=device, dtype=torch.float32)

    h_positions = build_sliding_positions(height, tile_size, tile_overlap)
    w_positions = build_sliding_positions(width, tile_size, tile_overlap)

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for top in h_positions:
        for left in w_positions:
            tile = input_x[:, :, top : top + tile_size, left : left + tile_size]
            with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
                tile_outputs = model(tile)

            for key in output_keys:
                if key not in tile_outputs:
                    continue
                tile_tensor = tile_outputs[key].float()
                if key not in accum_outputs:
                    channels = tile_tensor.shape[1]
                    accum_outputs[key] = torch.zeros(
                        (1, channels, height, width),
                        device=device,
                        dtype=torch.float32,
                    )
                accum_outputs[key][:, :, top : top + tile_size, left : left + tile_size] += tile_tensor

            accum_count[:, :, top : top + tile_size, left : left + tile_size] += 1.0

    return {key: value / accum_count for key, value in accum_outputs.items()}


__all__ = [
    "build_sliding_positions",
    "compute_image_metrics",
    "compute_psnr",
    "compute_ssim",
    "sliding_window_inference",
]
