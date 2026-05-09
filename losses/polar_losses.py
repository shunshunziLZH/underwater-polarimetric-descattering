from typing import Dict, Optional, Tuple

import torch
from torch.nn import functional as F

from utils.stokes import compute_stokes


def total_variation(x: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: [B, C, H, W]

    Returns:
        tv_loss: scalar tensor
    """
    if x.ndim != 4:
        raise ValueError("total_variation expects x with shape [B, C, H, W].")

    grad_h = x[:, :, 1:, :] - x[:, :, :-1, :]
    grad_w = x[:, :, :, 1:] - x[:, :, :, :-1]
    return grad_h.abs().mean() + grad_w.abs().mean()


def edge_aware_smoothness(pred: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
    """
    Args:
        pred: [B, C, H, W]
        guide: [B, Cg, H, W]

    Returns:
        smooth_loss: scalar tensor
    """
    if pred.ndim != 4 or guide.ndim != 4:
        raise ValueError("edge_aware_smoothness expects 4D tensors.")

    if pred.shape[0] != guide.shape[0] or pred.shape[-2:] != guide.shape[-2:]:
        raise ValueError("pred and guide must share the same batch and spatial size.")

    pred_grad_h = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    pred_grad_w = pred[:, :, :, 1:] - pred[:, :, :, :-1]

    guide_grad_h = guide[:, :, 1:, :] - guide[:, :, :-1, :]
    guide_grad_w = guide[:, :, :, 1:] - guide[:, :, :, :-1]

    weight_h = torch.exp(-guide_grad_h.abs().mean(dim=1, keepdim=True))
    weight_w = torch.exp(-guide_grad_w.abs().mean(dim=1, keepdim=True))

    smooth_h = (pred_grad_h.abs() * weight_h).mean()
    smooth_w = (pred_grad_w.abs() * weight_w).mean()
    return smooth_h + smooth_w


def spatial_gradient_maps(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        x: [B, C, H, W]

    Returns:
        grad_h: [B, C, H, W]
        grad_w: [B, C, H, W]
    """
    if x.ndim != 4:
        raise ValueError("spatial_gradient_maps expects x with shape [B, C, H, W].")

    grad_h = x[:, :, 1:, :] - x[:, :, :-1, :]
    grad_w = x[:, :, :, 1:] - x[:, :, :, :-1]

    grad_h = F.pad(grad_h, pad=(0, 0, 0, 1), mode="replicate")
    grad_w = F.pad(grad_w, pad=(0, 1, 0, 0), mode="replicate")
    return grad_h, grad_w


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Args:
        pred: [B, C, H, W]
        target: [B, C, H, W]

    Returns:
        grad_loss: scalar tensor
    """
    if pred.shape != target.shape:
        raise ValueError("gradient_loss expects pred and target with the same shape.")

    pred_grad_h, pred_grad_w = spatial_gradient_maps(pred)
    target_grad_h, target_grad_w = spatial_gradient_maps(target)

    loss_h = F.l1_loss(pred_grad_h, target_grad_h)
    loss_w = F.l1_loss(pred_grad_w, target_grad_w)
    return loss_h + loss_w


def build_edge_target_from_rgb(target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Build a soft edge target from the RGB supervision image.

    Args:
        target: [B, 3, H, W]

    Returns:
        edge_target: [B, 1, H, W]
    """
    if target.ndim != 4 or target.shape[1] != 3:
        raise ValueError("build_edge_target_from_rgb expects target with shape [B, 3, H, W].")

    target_gray = target.mean(dim=1, keepdim=True)
    grad_h, grad_w = spatial_gradient_maps(target_gray)
    edge_target = torch.sqrt(grad_h * grad_h + grad_w * grad_w + eps)

    edge_target_flat = edge_target.flatten(start_dim=1)
    edge_scale = edge_target_flat.amax(dim=1, keepdim=True).view(-1, 1, 1, 1)
    edge_target = edge_target / (edge_scale + eps)
    return torch.clamp(edge_target, min=0.0, max=1.0)


def compute_basic_loss(
    outputs: Dict[str, torch.Tensor],
    target: torch.Tensor,
    input_x: Optional[torch.Tensor] = None,
    s0: Optional[torch.Tensor] = None,
    lambda_rec: float = 1.0,
    lambda_grad: float = 0.05,
    lambda_phy: float = 0.1,
    lambda_edge: float = 0.02,
    lambda_res: float = 0.005,
    lambda_smooth: float = 0.02,
) -> Dict[str, torch.Tensor]:
    """
    Args:
        outputs: model output dict
        target: [B, 3, H, W]
        input_x: [B, 9, H, W], optional, used to compute S0_rgb
        s0: [B, 3, H, W] or [B, 1, H, W], optional

    Returns:
        loss_dict:
            loss
            l_rec
            l_grad
            l_phy
            l_edge
            l_res
            l_smooth
    """
    required_keys = ["t_final", "t_phy", "p_scat", "gap", "residual"]
    missing_keys = [key for key in required_keys if key not in outputs]
    if missing_keys:
        raise KeyError(f"Missing required outputs for compute_basic_loss: {missing_keys}")

    t_final = outputs["t_final"]
    t_phy = outputs["t_phy"]
    p_scat = outputs["p_scat"]
    residual = outputs["residual"]
    edge = outputs.get("edge")

    if target.ndim != 4 or target.shape[1] != 3:
        raise ValueError("target must have shape [B, 3, H, W].")

    if t_final.shape != target.shape or t_phy.shape != target.shape:
        raise ValueError("t_final, t_phy and target must have the same shape.")

    if p_scat.ndim != 4 or p_scat.shape[1] != 1:
        raise ValueError("p_scat must have shape [B, 1, H, W].")

    gap = outputs["gap"]
    if gap.ndim != 4 or gap.shape[1] != 1:
        raise ValueError("gap must have shape [B, 1, H, W].")
    if gap.shape[0] != target.shape[0] or gap.shape[-2:] != target.shape[-2:]:
        raise ValueError("gap must share batch and spatial size with target.")

    if residual.shape != target.shape:
        raise ValueError("residual and target must have the same shape.")

    if edge is not None:
        if edge.ndim != 4 or edge.shape[1] != 1:
            raise ValueError("edge must have shape [B, 1, H, W].")
        if edge.shape[0] != target.shape[0] or edge.shape[-2:] != target.shape[-2:]:
            raise ValueError("edge must share batch and spatial size with target.")

    if s0 is None:
        if input_x is None:
            raise ValueError("compute_basic_loss requires either s0 or input_x.")
        s0, _, _ = compute_stokes(input_x)

    if s0.ndim != 4:
        raise ValueError("s0 must have shape [B, C, H, W].")

    if s0.shape[1] == 3:
        guide = s0.mean(dim=1, keepdim=True)
    elif s0.shape[1] == 1:
        guide = s0
    else:
        raise ValueError("s0 must have either 1 or 3 channels.")

    l_rec = F.l1_loss(t_final, target)
    l_grad = gradient_loss(t_final, target)

    # Use a clamped version for supervision so very large physical outliers do not dominate training.
    t_phy_for_loss = torch.clamp(t_phy, min=0.0, max=1.0)
    l_phy = F.l1_loss(t_phy_for_loss, target)

    if edge is not None:
        edge_target = build_edge_target_from_rgb(target)
        edge_prob = torch.sigmoid(edge)
        l_edge = F.l1_loss(edge_prob, edge_target)
    else:
        l_edge = target.new_tensor(0.0)

    l_res = residual.abs().mean()
    l_smooth = edge_aware_smoothness(gap, guide)

    loss = (
        lambda_rec * l_rec
        + lambda_grad * l_grad
        + lambda_phy * l_phy
        + lambda_edge * l_edge
        + lambda_res * l_res
        + lambda_smooth * l_smooth
    )

    return {
        "loss": loss,
        "l_rec": l_rec,
        "l_grad": l_grad,
        "l_phy": l_phy,
        "l_edge": l_edge,
        "l_res": l_res,
        "l_smooth": l_smooth,
    }


__all__ = [
    "total_variation",
    "edge_aware_smoothness",
    "spatial_gradient_maps",
    "gradient_loss",
    "build_edge_target_from_rgb",
    "compute_basic_loss",
]
