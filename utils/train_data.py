import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


def load_rgb_image_as_tensor(image_path: Path) -> torch.Tensor:
    """
    Load one RGB image and convert it to a float tensor in [0, 1].

    Args:
        image_path: image file path

    Returns:
        image_tensor: [3, H, W]
    """
    image = Image.open(image_path).convert("RGB")
    try:
        byte_tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        image_tensor = byte_tensor.view(image.height, image.width, 3).permute(2, 0, 1).contiguous()
        return image_tensor.float() / 255.0
    finally:
        image.close()


@dataclass
class SampleRecord:
    """
    One standardized training sample record loaded from samples.csv.
    """

    scene_id: str
    sample_id: str
    split_group: str
    is_clean_reference: bool
    sample_index_raw: int
    sample_index_std: int
    ntu_raw: str
    ntu_value: float
    raw_sample_dir: str
    std_sample_dir: str
    pol_000_path: str
    pol_060_path: str
    pol_120_path: str
    intensity_path: str
    target_clean_intensity_path: str


def parse_bool(value: str) -> bool:
    """
    Parse a CSV boolean field.
    """
    return value.strip().lower() == "true"


def load_sample_records(metadata_csv_path: Path) -> List[SampleRecord]:
    """
    Load standardized sample records from CSV metadata.
    """
    records: List[SampleRecord] = []
    with metadata_csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            records.append(
                SampleRecord(
                    scene_id=row["scene_id"],
                    sample_id=row["sample_id"],
                    split_group=row["split_group"],
                    is_clean_reference=parse_bool(row["is_clean_reference"]),
                    sample_index_raw=int(row["sample_index_raw"]),
                    sample_index_std=int(row["sample_index_std"]),
                    ntu_raw=row["ntu_raw"],
                    ntu_value=float(row["ntu_value"]),
                    raw_sample_dir=row["raw_sample_dir"],
                    std_sample_dir=row["std_sample_dir"],
                    pol_000_path=row["pol_000_path"],
                    pol_060_path=row["pol_060_path"],
                    pol_120_path=row["pol_120_path"],
                    intensity_path=row["intensity_path"],
                    target_clean_intensity_path=row["target_clean_intensity_path"],
                )
            )
    return records


def generate_scene_split(
    scene_ids: Sequence[str],
    seed: int,
    train_scene_count: int,
    val_scene_count: int,
    test_scene_count: int,
) -> Dict[str, List[str]]:
    """
    Generate a deterministic scene-level split.
    """
    total_expected = train_scene_count + val_scene_count + test_scene_count
    if len(scene_ids) != total_expected:
        raise ValueError(
            f"Scene split expects {total_expected} scenes, but got {len(scene_ids)} scenes."
        )

    shuffled_scene_ids = list(scene_ids)
    random.Random(seed).shuffle(shuffled_scene_ids)

    train_scene_ids = sorted(shuffled_scene_ids[:train_scene_count])
    val_scene_ids = sorted(shuffled_scene_ids[train_scene_count : train_scene_count + val_scene_count])
    test_scene_ids = sorted(shuffled_scene_ids[-test_scene_count:])

    return {
        "train": train_scene_ids,
        "val": val_scene_ids,
        "test": test_scene_ids,
    }


def save_scene_split(metadata_root: Path, split_dict: Dict[str, List[str]], seed: int) -> None:
    """
    Save the generated scene split to JSON and CSV files.
    """
    json_path = metadata_root / f"scene_split_seed{seed}.json"
    csv_path = metadata_root / f"scene_split_seed{seed}.csv"

    with json_path.open("w", encoding="utf-8") as file_obj:
        json.dump(split_dict, file_obj, indent=2, ensure_ascii=False)

    with csv_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=["scene_id", "split_group"])
        writer.writeheader()
        for split_group, split_scene_ids in split_dict.items():
            for scene_id in split_scene_ids:
                writer.writerow({"scene_id": scene_id, "split_group": split_group})


def select_records_by_scene(
    records: Sequence[SampleRecord],
    allowed_scene_ids: Sequence[str],
    include_clean_reference: bool,
) -> List[SampleRecord]:
    """
    Filter sample records by scene and clean/turbid role.
    """
    allowed_scene_id_set = set(allowed_scene_ids)
    filtered_records: List[SampleRecord] = []
    for record in records:
        if record.scene_id not in allowed_scene_id_set:
            continue
        if not include_clean_reference and record.is_clean_reference:
            continue
        filtered_records.append(record)

    filtered_records.sort(key=lambda item: (item.scene_id, item.sample_index_std, item.sample_id))
    return filtered_records


def random_crop_tensors(
    tensors: Sequence[torch.Tensor],
    crop_size: int,
) -> List[torch.Tensor]:
    """
    Apply the same random crop to a list of tensors.
    """
    if not tensors:
        raise ValueError("random_crop_tensors expects a non-empty tensor list.")

    _, height, width = tensors[0].shape
    if height < crop_size or width < crop_size:
        raise ValueError(
            f"Crop size {crop_size} is larger than image size {(height, width)}."
        )

    top = random.randint(0, height - crop_size)
    left = random.randint(0, width - crop_size)

    cropped_tensors: List[torch.Tensor] = []
    for tensor in tensors:
        cropped_tensors.append(tensor[:, top : top + crop_size, left : left + crop_size])
    return cropped_tensors


def apply_paired_augmentation(
    tensors: Sequence[torch.Tensor],
    crop_size: int,
) -> List[torch.Tensor]:
    """
    Apply paired random crop to multiple tensors.

    Geometric flips and rotations are intentionally disabled for the polarization
    input because they can change the physical meaning of the 0/60/120-degree
    channels unless the angle channels are transformed accordingly.
    """
    return random_crop_tensors(tensors=tensors, crop_size=crop_size)


class StandardizedPolarTrainDataset(Dataset):
    """
    Training dataset that returns cropped and augmented turbid-clean pairs.
    """

    def __init__(
        self,
        data_root: Path,
        records: Sequence[SampleRecord],
        crop_size: int,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.records = list(records)
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]

        pol_000 = load_rgb_image_as_tensor(self.data_root / record.pol_000_path)
        pol_060 = load_rgb_image_as_tensor(self.data_root / record.pol_060_path)
        pol_120 = load_rgb_image_as_tensor(self.data_root / record.pol_120_path)
        input_intensity = load_rgb_image_as_tensor(self.data_root / record.intensity_path)
        target = load_rgb_image_as_tensor(self.data_root / record.target_clean_intensity_path)

        pol_000, pol_060, pol_120, input_intensity, target = apply_paired_augmentation(
            tensors=[pol_000, pol_060, pol_120, input_intensity, target],
            crop_size=self.crop_size,
        )

        input_x = torch.cat([pol_000, pol_060, pol_120], dim=0)
        return {
            "input_x": input_x,
            "target": target,
            "input_intensity": input_intensity,
            "scene_id": record.scene_id,
            "sample_id": record.sample_id,
            "ntu_value": record.ntu_value,
        }


class StandardizedPolarEvalDataset(Dataset):
    """
    Validation or test dataset that returns full-resolution turbid-clean pairs.
    """

    def __init__(
        self,
        data_root: Path,
        records: Sequence[SampleRecord],
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]

        pol_000 = load_rgb_image_as_tensor(self.data_root / record.pol_000_path)
        pol_060 = load_rgb_image_as_tensor(self.data_root / record.pol_060_path)
        pol_120 = load_rgb_image_as_tensor(self.data_root / record.pol_120_path)
        input_intensity = load_rgb_image_as_tensor(self.data_root / record.intensity_path)
        target = load_rgb_image_as_tensor(self.data_root / record.target_clean_intensity_path)

        input_x = torch.cat([pol_000, pol_060, pol_120], dim=0)
        return {
            "input_x": input_x,
            "target": target,
            "input_intensity": input_intensity,
            "scene_id": record.scene_id,
            "sample_id": record.sample_id,
            "ntu_value": record.ntu_value,
        }


__all__ = [
    "SampleRecord",
    "StandardizedPolarTrainDataset",
    "StandardizedPolarEvalDataset",
    "apply_paired_augmentation",
    "generate_scene_split",
    "load_sample_records",
    "save_scene_split",
    "select_records_by_scene",
]
