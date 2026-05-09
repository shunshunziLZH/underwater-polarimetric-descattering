import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.polar_net import StructureScatteringPolarNet
from train import TrainConfig, build_dataloaders, move_batch_to_device
from utils.image_metrics import compute_image_metrics, sliding_window_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze how much RefineHead changes the physics output.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="DATA_STD")
    parser.add_argument("--metadata-csv-path", type=str, default="DATA_STD/metadata/samples.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-scene-count", type=int, default=17)
    parser.add_argument("--val-scene-count", type=int, default=2)
    parser.add_argument("--test-scene-count", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-overlap", type=int, default=64)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--limit-samples", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def evaluate_refine_effect(
    model: StructureScatteringPolarNet,
    eval_loader,
    device: torch.device,
    tile_size: int,
    tile_overlap: int,
    limit_samples: int,
) -> Dict[str, float]:
    model.eval()

    t_phy_psnr_values: List[float] = []
    t_final_psnr_values: List[float] = []
    t_phy_ssim_values: List[float] = []
    t_final_ssim_values: List[float] = []
    mean_abs_delta_values: List[float] = []

    for sample_index, batch in enumerate(eval_loader, start=1):
        batch = move_batch_to_device(batch, device)
        input_x = batch["input_x"]
        target = torch.nan_to_num(
            batch["target"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)

        stitched_outputs = sliding_window_inference(
            model=model,
            input_x=input_x,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            amp_enabled=False,
        )

        t_phy = torch.nan_to_num(
            stitched_outputs["t_phy"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        t_final = torch.nan_to_num(
            stitched_outputs["t_final"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)

        t_phy_metrics = compute_image_metrics(pred=t_phy, target=target)
        t_final_metrics = compute_image_metrics(pred=t_final, target=target)

        t_phy_psnr_values.append(t_phy_metrics["psnr"])
        t_final_psnr_values.append(t_final_metrics["psnr"])
        t_phy_ssim_values.append(t_phy_metrics["ssim"])
        t_final_ssim_values.append(t_final_metrics["ssim"])
        mean_abs_delta_values.append(torch.mean(torch.abs(t_final - t_phy)).item())

        if limit_samples > 0 and sample_index >= limit_samples:
            break

    sample_count = len(t_final_psnr_values)
    if sample_count == 0:
        raise RuntimeError("No samples were evaluated.")

    mean_t_phy_psnr = sum(t_phy_psnr_values) / sample_count
    mean_t_final_psnr = sum(t_final_psnr_values) / sample_count
    mean_t_phy_ssim = sum(t_phy_ssim_values) / sample_count
    mean_t_final_ssim = sum(t_final_ssim_values) / sample_count

    return {
        "sample_count": sample_count,
        "t_phy_psnr": mean_t_phy_psnr,
        "t_final_psnr": mean_t_final_psnr,
        "psnr_gain": mean_t_final_psnr - mean_t_phy_psnr,
        "t_phy_ssim": mean_t_phy_ssim,
        "t_final_ssim": mean_t_final_ssim,
        "ssim_gain": mean_t_final_ssim - mean_t_phy_ssim,
        "mean_abs_t_final_minus_t_phy": sum(mean_abs_delta_values) / sample_count,
    }


def main() -> None:
    args = parse_args()

    config = TrainConfig(
        data_root=args.data_root,
        metadata_csv_path=args.metadata_csv_path,
        seed=args.seed,
        train_scene_count=args.train_scene_count,
        val_scene_count=args.val_scene_count,
        test_scene_count=args.test_scene_count,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )

    dataloader_dict = build_dataloaders(config=config)
    eval_loader = dataloader_dict["val_loader"] if args.split == "val" else dataloader_dict["test_loader"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StructureScatteringPolarNet().to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    results = evaluate_refine_effect(
        model=model,
        eval_loader=eval_loader,
        device=device,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        limit_samples=args.limit_samples,
    )

    print(json.dumps({"checkpoint": args.checkpoint, "split": args.split, **results}, indent=2))


if __name__ == "__main__":
    main()
