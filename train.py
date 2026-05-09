import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from losses.polar_losses import compute_basic_loss
from models.polar_net import StructureScatteringPolarNet
from utils.image_metrics import compute_image_metrics, sliding_window_inference
from utils.train_data import (
    StandardizedPolarEvalDataset,
    StandardizedPolarTrainDataset,
    generate_scene_split,
    load_sample_records,
    save_scene_split,
    select_records_by_scene,
)


@dataclass
class TrainConfig:
    """
    Stage-1 result-oriented training configuration.
    """

    data_root: str = "DATA_STD"
    metadata_csv_path: str = "DATA_STD/metadata/samples.csv"
    output_dir: str = "runs/stage1_result_first"
    seed: int = 42
    train_scene_count: int = 17
    val_scene_count: int = 2
    test_scene_count: int = 2
    train_crop_size: int = 256
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_workers: int = 2
    amp_enabled: bool = True
    optimizer_name: str = "Adam"
    initial_lr: float = 1e-4
    lr_decay_start_epoch: int = 100
    min_lr_ratio: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0
    epochs: int = 200
    val_interval: int = 10
    tile_size: int = 768
    tile_overlap: int = 64
    num_visualizations: int = 4
    limit_train_batches: int = 0
    limit_val_samples: int = 0
    limit_test_samples: int = 0
    resume_from: str = ""


def parse_args() -> TrainConfig:
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(description="Train the RGB polarization de-scattering model.")
    parser.add_argument("--data-root", type=str, default=TrainConfig.data_root)
    parser.add_argument("--metadata-csv-path", type=str, default=TrainConfig.metadata_csv_path)
    parser.add_argument("--output-dir", type=str, default=TrainConfig.output_dir)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--train-crop-size", type=int, default=TrainConfig.train_crop_size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=TrainConfig.gradient_accumulation_steps,
    )
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--initial-lr", type=float, default=TrainConfig.initial_lr)
    parser.add_argument("--lr-decay-start-epoch", type=int, default=TrainConfig.lr_decay_start_epoch)
    parser.add_argument("--min-lr-ratio", type=float, default=TrainConfig.min_lr_ratio)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--val-interval", type=int, default=TrainConfig.val_interval)
    parser.add_argument("--tile-size", type=int, default=TrainConfig.tile_size)
    parser.add_argument("--tile-overlap", type=int, default=TrainConfig.tile_overlap)
    parser.add_argument("--num-visualizations", type=int, default=TrainConfig.num_visualizations)
    parser.add_argument("--limit-train-batches", type=int, default=TrainConfig.limit_train_batches)
    parser.add_argument("--limit-val-samples", type=int, default=TrainConfig.limit_val_samples)
    parser.add_argument("--limit-test-samples", type=int, default=TrainConfig.limit_test_samples)
    parser.add_argument("--resume-from", type=str, default=TrainConfig.resume_from)
    parser.add_argument("--disable-amp", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        data_root=args.data_root,
        metadata_csv_path=args.metadata_csv_path,
        output_dir=args.output_dir,
        seed=args.seed,
        train_crop_size=args.train_crop_size,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_workers=args.num_workers,
        amp_enabled=not args.disable_amp,
        initial_lr=args.initial_lr,
        lr_decay_start_epoch=args.lr_decay_start_epoch,
        min_lr_ratio=args.min_lr_ratio,
        epochs=args.epochs,
        val_interval=args.val_interval,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        num_visualizations=args.num_visualizations,
        limit_train_batches=args.limit_train_batches,
        limit_val_samples=args.limit_val_samples,
        limit_test_samples=args.limit_test_samples,
        resume_from=args.resume_from,
    )


def set_global_seed(seed: int) -> None:
    """
    Make training as reproducible as possible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        # Fixed-size training crops benefit from cuDNN autotuning on this workload.
        torch.backends.cudnn.benchmark = True


def prepare_output_dirs(output_dir: Path) -> Dict[str, Path]:
    """
    Create the output directory tree for one training run.
    """
    checkpoints_dir = output_dir / "checkpoints"
    visualizations_dir = output_dir / "visualizations"
    logs_dir = output_dir / "logs"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    visualizations_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    return {
        "checkpoints": checkpoints_dir,
        "visualizations": visualizations_dir,
        "logs": logs_dir,
    }


def save_config(config: TrainConfig, logs_dir: Path) -> None:
    """
    Save the training configuration to disk.
    """
    with (logs_dir / "config.json").open("w", encoding="utf-8") as file_obj:
        json.dump(asdict(config), file_obj, indent=2, ensure_ascii=False)


def build_dataloaders(config: TrainConfig) -> Dict[str, object]:
    """
    Build scene-level splits and dataloaders from DATA_STD metadata.
    """
    data_root = Path(config.data_root)
    metadata_csv_path = Path(config.metadata_csv_path)
    metadata_root = metadata_csv_path.parent

    sample_records = load_sample_records(metadata_csv_path)
    scene_ids = sorted({record.scene_id for record in sample_records})

    split_dict = generate_scene_split(
        scene_ids=scene_ids,
        seed=config.seed,
        train_scene_count=config.train_scene_count,
        val_scene_count=config.val_scene_count,
        test_scene_count=config.test_scene_count,
    )
    save_scene_split(metadata_root=metadata_root, split_dict=split_dict, seed=config.seed)

    train_records = select_records_by_scene(
        records=sample_records,
        allowed_scene_ids=split_dict["train"],
        include_clean_reference=False,
    )
    val_records = select_records_by_scene(
        records=sample_records,
        allowed_scene_ids=split_dict["val"],
        include_clean_reference=False,
    )
    test_records = select_records_by_scene(
        records=sample_records,
        allowed_scene_ids=split_dict["test"],
        include_clean_reference=False,
    )

    train_dataset = StandardizedPolarTrainDataset(
        data_root=data_root,
        records=train_records,
        crop_size=config.train_crop_size,
    )
    val_dataset = StandardizedPolarEvalDataset(data_root=data_root, records=val_records)
    test_dataset = StandardizedPolarEvalDataset(data_root=data_root, records=test_records)
    dataloader_kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if config.num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
        dataloader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        **dataloader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        **dataloader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        **dataloader_kwargs,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "split_dict": split_dict,
    }


def move_batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    """
    Move tensor items in a batch dictionary onto the target device.
    """
    moved_batch: Dict[str, object] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved_batch[key] = value.to(device, non_blocking=True)
        else:
            moved_batch[key] = value
    return moved_batch


def set_epoch_learning_rate(
    optimizer: torch.optim.Optimizer,
    initial_lr: float,
    epoch: int,
    total_epochs: int,
    decay_start_epoch: int,
    min_lr_ratio: float,
) -> float:
    """
    Apply fixed-then-linear-decay learning rate policy.
    """
    if total_epochs <= 0:
        raise ValueError("total_epochs must be a positive integer.")
    if decay_start_epoch < 0:
        raise ValueError("decay_start_epoch must be non-negative.")
    if min_lr_ratio < 0.0 or min_lr_ratio > 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1].")

    min_lr = initial_lr * min_lr_ratio
    if epoch <= decay_start_epoch:
        learning_rate = initial_lr
    else:
        decay_span = max(total_epochs - decay_start_epoch, 1)
        decay_progress = min(1.0, (epoch - decay_start_epoch) / decay_span)
        learning_rate = initial_lr - (initial_lr - min_lr) * decay_progress

    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate
    return learning_rate


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_psnr: float,
    config: TrainConfig,
) -> None:
    """
    Save one training checkpoint.
    """
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_psnr": best_psnr,
            "config": asdict(config),
        },
        checkpoint_path,
    )


def load_checkpoint_for_resume(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> Dict[str, object]:
    """
    Load a training checkpoint and restore model, optimizer, and scaler states.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


def tensor_to_uint8_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert one RGB or single-channel tensor in [0, 1] into a uint8 HWC array.
    """
    tensor = torch.nan_to_num(tensor.detach().cpu(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return array


def save_visualization_strip(
    save_path: Path,
    input_intensity: torch.Tensor,
    t_phy: torch.Tensor,
    t_final: torch.Tensor,
    target: torch.Tensor,
    p_obj: Optional[torch.Tensor] = None,
    p_scat: Optional[torch.Tensor] = None,
    gap: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
) -> None:
    """
    Save one horizontal visualization strip for validation or testing.
    """
    panels = [
        tensor_to_uint8_image(input_intensity),
        tensor_to_uint8_image(t_phy),
        tensor_to_uint8_image(t_final),
        tensor_to_uint8_image(target),
    ]
    for optional_tensor in (p_obj, p_scat, gap, gate):
        if optional_tensor is not None:
            panels.append(tensor_to_uint8_image(optional_tensor))
    strip = np.concatenate(panels, axis=1)
    image = Image.fromarray(strip)
    image.save(save_path)


def ensure_finite_tensors(tensor_dict: Dict[str, torch.Tensor], context: str) -> None:
    """
    Fail early when a tensor contains NaN or Inf so the unstable module is easier to locate.
    """
    for name, tensor in tensor_dict.items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"{context}: {name} contains NaN or Inf.")


def append_history_row(history_csv_path: Path, row: Dict[str, object]) -> None:
    """
    Append one epoch summary to the history CSV file.
    """
    file_exists = history_csv_path.is_file()
    with history_csv_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def trim_history_after_epoch(history_csv_path: Path, max_epoch: int) -> None:
    """
    Keep history rows only up to max_epoch when resuming from an existing run.
    """
    if not history_csv_path.is_file():
        return

    with history_csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        rows = [row for row in reader if int(row["epoch"]) <= max_epoch]
        fieldnames = reader.fieldnames

    if not fieldnames:
        return

    with history_csv_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_one_epoch(
    model: StructureScatteringPolarNet,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    gradient_accumulation_steps: int,
    limit_train_batches: int,
) -> Dict[str, float]:
    """
    Run one training epoch.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss_sums: Dict[str, float] = {
        "loss": 0.0,
        "l_rec": 0.0,
        "l_grad": 0.0,
        "l_phy": 0.0,
        "l_edge": 0.0,
        "l_res": 0.0,
        "l_smooth": 0.0,
        "gap_mean": 0.0,
        "gate_mean": 0.0,
    }
    running_extreme_stats: Dict[str, float] = {
        "gap_min": float("inf"),
        "p1_max": float("-inf"),
        "p2_max": float("-inf"),
        "t_phy_abs_max": float("-inf"),
    }
    batch_count = 0

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for batch_index, batch in enumerate(train_loader, start=1):
        batch = move_batch_to_device(batch, device)
        input_x = batch["input_x"]
        target = batch["target"]

        with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
            outputs = model(input_x)
            ensure_finite_tensors(
                {
                    "t_phy": outputs["t_phy"],
                    "p_obj": outputs["p_obj"],
                    "p_scat": outputs["p_scat"],
                    "gap": outputs["gap"],
                    "p1": outputs["p1"],
                    "p2": outputs["p2"],
                    "gate": outputs["gate"],
                },
                context=f"train batch {batch_index} model output",
            )
            loss_dict = compute_basic_loss(outputs=outputs, target=target, input_x=input_x)
            ensure_finite_tensors(loss_dict, context=f"train batch {batch_index} loss")
            scaled_loss = loss_dict["loss"] / gradient_accumulation_steps

        scaler.scale(scaled_loss).backward()

        if batch_index % gradient_accumulation_steps == 0 or batch_index == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for key in running_loss_sums:
            if key in loss_dict:
                running_loss_sums[key] += float(loss_dict[key].detach().item())
        running_loss_sums["gap_mean"] += float(outputs["gap"].detach().mean().item())
        running_loss_sums["gate_mean"] += float(outputs["gate"].detach().mean().item())
        running_extreme_stats["gap_min"] = min(
            running_extreme_stats["gap_min"],
            float(outputs["gap"].detach().min().item()),
        )
        running_extreme_stats["p1_max"] = max(
            running_extreme_stats["p1_max"],
            float(outputs["p1"].detach().max().item()),
        )
        running_extreme_stats["p2_max"] = max(
            running_extreme_stats["p2_max"],
            float(outputs["p2"].detach().max().item()),
        )
        running_extreme_stats["t_phy_abs_max"] = max(
            running_extreme_stats["t_phy_abs_max"],
            float(outputs["t_phy"].detach().abs().max().item()),
        )
        batch_count += 1

        if limit_train_batches > 0 and batch_count >= limit_train_batches:
            break

    averaged_metrics = {
        key: value / max(batch_count, 1) for key, value in running_loss_sums.items()
    }
    return {**averaged_metrics, **running_extreme_stats}


@torch.no_grad()
def evaluate_model(
    model: StructureScatteringPolarNet,
    eval_loader: DataLoader,
    device: torch.device,
    tile_size: int,
    tile_overlap: int,
    amp_enabled: bool,
    visualization_dir: Optional[Path],
    num_visualizations: int,
    limit_eval_samples: int,
) -> Dict[str, float]:
    """
    Run full-image tiled evaluation and optionally save visualization strips.
    """
    model.eval()

    metrics_sum = {"psnr": 0.0, "ssim": 0.0}
    sample_count = 0

    for batch_index, batch in enumerate(eval_loader, start=1):
        batch = move_batch_to_device(batch, device)
        input_x = batch["input_x"]
        target = batch["target"]
        input_intensity = batch["input_intensity"]

        stitched_outputs = sliding_window_inference(
            model=model,
            input_x=input_x,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            amp_enabled=amp_enabled,
        )

        t_final = torch.nan_to_num(
            stitched_outputs["t_final"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        t_phy = torch.nan_to_num(
            stitched_outputs["t_phy"], nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        p_obj = stitched_outputs.get("p_obj")
        p_scat = stitched_outputs.get("p_scat")
        gap = stitched_outputs.get("gap")
        gate = stitched_outputs.get("gate")
        target = torch.nan_to_num(target, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        metrics = compute_image_metrics(pred=t_final, target=target)
        metrics_sum["psnr"] += metrics["psnr"]
        metrics_sum["ssim"] += metrics["ssim"]
        sample_count += 1

        if visualization_dir is not None and sample_count <= num_visualizations:
            scene_id = batch["scene_id"][0]
            sample_id = batch["sample_id"][0]
            visualization_path = visualization_dir / f"{scene_id}_{sample_id}.png"
            save_visualization_strip(
                save_path=visualization_path,
                input_intensity=input_intensity[0],
                t_phy=t_phy[0],
                t_final=t_final[0],
                target=target[0],
                p_obj=p_obj[0] if p_obj is not None else None,
                p_scat=p_scat[0] if p_scat is not None else None,
                gap=gap[0] if gap is not None else None,
                gate=gate[0] if gate is not None else None,
            )

        if limit_eval_samples > 0 and sample_count >= limit_eval_samples:
            break

    if sample_count == 0:
        raise RuntimeError("Evaluation loader did not produce any samples.")

    return {
        "psnr": metrics_sum["psnr"] / sample_count,
        "ssim": metrics_sum["ssim"] / sample_count,
    }


def main() -> None:
    config = parse_args()
    set_global_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = config.amp_enabled and device.type == "cuda"

    output_dir = Path(config.output_dir)
    output_paths = prepare_output_dirs(output_dir)
    save_config(config=config, logs_dir=output_paths["logs"])

    dataloader_dict = build_dataloaders(config=config)
    train_loader = dataloader_dict["train_loader"]
    val_loader = dataloader_dict["val_loader"]
    test_loader = dataloader_dict["test_loader"]

    model = StructureScatteringPolarNet().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.initial_lr,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history_csv_path = output_paths["logs"] / "history.csv"
    best_psnr = float("-inf")
    best_epoch = 0
    start_epoch = 1

    if config.resume_from:
        resume_path = Path(config.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        checkpoint = load_checkpoint_for_resume(
            checkpoint_path=resume_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
        )
        resumed_epoch = int(checkpoint["epoch"])
        best_psnr = float(checkpoint.get("best_psnr", float("-inf")))
        start_epoch = resumed_epoch + 1

        trim_history_after_epoch(history_csv_path=history_csv_path, max_epoch=resumed_epoch)

        print(f"Resumed from checkpoint: {resume_path}")
        print(f"Resume epoch: {resumed_epoch}")
        print(f"Best val PSNR so far: {best_psnr:.4f}")

    print(f"Device: {device}")
    print(f"AMP enabled: {amp_enabled}")
    print(f"Train batches per epoch: {len(train_loader)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    for epoch in range(start_epoch, config.epochs + 1):
        current_lr = set_epoch_learning_rate(
            optimizer=optimizer,
            initial_lr=config.initial_lr,
            epoch=epoch,
            total_epochs=config.epochs,
            decay_start_epoch=config.lr_decay_start_epoch,
            min_lr_ratio=config.min_lr_ratio,
        )

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            limit_train_batches=config.limit_train_batches,
        )

        epoch_row: Dict[str, object] = {
            "epoch": epoch,
            "lr": current_lr,
            **train_metrics,
        }

        if epoch % config.val_interval == 0 or epoch == config.epochs:
            epoch_visualization_dir = output_paths["visualizations"] / f"epoch_{epoch:03d}"
            epoch_visualization_dir.mkdir(parents=True, exist_ok=True)

            val_metrics = evaluate_model(
                model=model,
                eval_loader=val_loader,
                device=device,
                tile_size=config.tile_size,
                tile_overlap=config.tile_overlap,
                amp_enabled=amp_enabled,
                visualization_dir=epoch_visualization_dir,
                num_visualizations=config.num_visualizations,
                limit_eval_samples=config.limit_val_samples,
            )
            epoch_row["val_psnr"] = val_metrics["psnr"]
            epoch_row["val_ssim"] = val_metrics["ssim"]

            if val_metrics["psnr"] > best_psnr:
                best_psnr = val_metrics["psnr"]
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path=output_paths["checkpoints"] / "best_psnr.pt",
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    best_psnr=best_psnr,
                    config=config,
                )

        save_checkpoint(
            checkpoint_path=output_paths["checkpoints"] / "last.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            best_psnr=best_psnr,
            config=config,
        )
        append_history_row(history_csv_path=history_csv_path, row=epoch_row)

        message = (
            f"Epoch {epoch:03d}/{config.epochs:03d} "
            f"lr={current_lr:.6e} "
            f"loss={train_metrics['loss']:.6f} "
            f"l_rec={train_metrics['l_rec']:.6f} "
            f"l_grad={train_metrics['l_grad']:.6f} "
            f"gap_min={train_metrics['gap_min']:.6f} "
            f"t_phy_abs_max={train_metrics['t_phy_abs_max']:.3f}"
        )
        if "val_psnr" in epoch_row and "val_ssim" in epoch_row:
            message += (
                f" val_psnr={epoch_row['val_psnr']:.4f}"
                f" val_ssim={epoch_row['val_ssim']:.4f}"
            )
        print(message)

    best_checkpoint_path = output_paths["checkpoints"] / "best_psnr.pt"
    if not best_checkpoint_path.is_file():
        best_checkpoint_path = output_paths["checkpoints"] / "last.pt"

    best_checkpoint = torch.load(
        best_checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_visualization_dir = output_paths["visualizations"] / "test_best"
    test_visualization_dir.mkdir(parents=True, exist_ok=True)
    test_metrics = evaluate_model(
        model=model,
        eval_loader=test_loader,
        device=device,
        tile_size=config.tile_size,
        tile_overlap=config.tile_overlap,
        amp_enabled=amp_enabled,
        visualization_dir=test_visualization_dir,
        num_visualizations=config.num_visualizations,
        limit_eval_samples=config.limit_test_samples,
    )

    summary = {
        "best_epoch": best_epoch,
        "best_val_psnr": best_psnr,
        "test_psnr": test_metrics["psnr"],
        "test_ssim": test_metrics["ssim"],
    }
    with (output_paths["logs"] / "summary.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary, file_obj, indent=2, ensure_ascii=False)

    print("Training complete.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
