from typing import Dict

import torch

from losses.polar_losses import compute_basic_loss
from models.polar_net import StructureScatteringPolarNet


def print_tensor_info(name: str, tensor: torch.Tensor) -> None:
    """Print shape and value statistics of a tensor."""
    tensor_detached = tensor.detach()
    min_value = tensor_detached.min().item()
    max_value = tensor_detached.max().item()
    mean_value = tensor_detached.mean().item()
    print(
        f"{name:10s} shape={tuple(tensor_detached.shape)} "
        f"min={min_value:.6f} max={max_value:.6f} mean={mean_value:.6f}"
    )


def check_no_nan_or_inf(name: str, tensor: torch.Tensor) -> None:
    """Check whether a tensor contains NaN or Inf."""
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"{name} contains NaN or Inf.")


def assert_shape(name: str, tensor: torch.Tensor, expected_shape: tuple[int, ...]) -> None:
    """Assert that tensor has the expected shape."""
    if tuple(tensor.shape) != expected_shape:
        raise AssertionError(
            f"{name} shape mismatch. Expected {expected_shape}, got {tuple(tensor.shape)}."
        )


def main() -> None:
    torch.manual_seed(0)

    # x: [B, 9, H, W]
    x = torch.rand(2, 9, 128, 128)
    # target: [B, 3, H, W]
    target = torch.rand(2, 3, 128, 128)

    delta = 0.03
    small_tolerance = 1e-6

    model = StructureScatteringPolarNet(delta=delta)
    model.train()

    outputs: Dict[str, torch.Tensor] = model(x)

    expected_shapes = {
        "t_final": (2, 3, 128, 128),
        "t_phy": (2, 3, 128, 128),
        "p_obj": (2, 1, 128, 128),
        "p_scat": (2, 1, 128, 128),
        "gap": (2, 1, 128, 128),
        "p1": (2, 1, 128, 128),
        "p2": (2, 1, 128, 128),
        "edge": (2, 1, 128, 128),
        "residual": (2, 3, 128, 128),
        "gate": (2, 1, 128, 128),
        "i_min": (2, 3, 128, 128),
        "i_max": (2, 3, 128, 128),
        "dolp": (2, 3, 128, 128),
        "alpha_min": (2,),
    }

    print("Forward outputs:")
    for key, expected_shape in expected_shapes.items():
        assert_shape(key, outputs[key], expected_shape)
        print_tensor_info(key, outputs[key])
        check_no_nan_or_inf(key, outputs[key])

    gap_min = (outputs["p_scat"] - outputs["p_obj"]).detach().min().item()
    print(f"min(p_scat - p_obj) = {gap_min:.6f}")
    if gap_min < delta - small_tolerance:
        raise AssertionError(
            f"Expected min(p_scat - p_obj) >= {delta - small_tolerance:.6f}, got {gap_min:.6f}."
        )

    loss_dict = compute_basic_loss(outputs=outputs, target=target, input_x=x)

    print("\nLosses:")
    for key, value in loss_dict.items():
        print(f"{key:10s} {value.detach().item():.6f}")
        check_no_nan_or_inf(key, value)

    loss = loss_dict["loss"]
    loss.backward()

    grad_norm_sum = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            grad_norm_sum += parameter.grad.detach().abs().mean().item()

    print("\nBackward success.")
    print(f"mean(abs(grad)) sum = {grad_norm_sum:.6f}")


if __name__ == "__main__":
    main()
