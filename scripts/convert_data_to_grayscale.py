import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image


IMAGE_COLUMNS: Sequence[str] = (
    "pol_000_path",
    "pol_060_path",
    "pol_120_path",
    "intensity_path",
    "target_clean_intensity_path",
)


def rgb_to_polarization_preserving_grayscale(rgb_image: Image.Image) -> Image.Image:
    """
    Convert one RGB image to a true single-channel grayscale image.

    The same linear projection is applied to every polarization angle image, which
    preserves inter-angle intensity relationships as much as possible when reducing
    RGB to one channel.
    """
    rgb_array = np.asarray(rgb_image.convert("RGB"), dtype=np.float32)

    # BT.709 luma weights applied consistently across all polarization views.
    gray_array = (
        0.2126 * rgb_array[..., 0]
        + 0.7152 * rgb_array[..., 1]
        + 0.0722 * rgb_array[..., 2]
    )
    gray_uint8 = np.clip(np.round(gray_array), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(gray_uint8, mode="L")


def copy_metadata_tree(input_root: Path, output_root: Path) -> None:
    metadata_input_dir = input_root / "metadata"
    metadata_output_dir = output_root / "metadata"
    metadata_output_dir.mkdir(parents=True, exist_ok=True)

    for metadata_path in metadata_input_dir.iterdir():
        target_path = metadata_output_dir / metadata_path.name
        if metadata_path.suffix.lower() == ".csv":
            target_path.write_text(metadata_path.read_text(encoding="utf-8"), encoding="utf-8")
        elif metadata_path.suffix.lower() == ".json":
            target_path.write_text(metadata_path.read_text(encoding="utf-8"), encoding="utf-8")


def iter_unique_image_paths(samples_csv_path: Path) -> Iterable[str]:
    with samples_csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        seen_paths = set()
        for row in reader:
            for column_name in IMAGE_COLUMNS:
                relative_path = row[column_name]
                if relative_path not in seen_paths:
                    seen_paths.add(relative_path)
                    yield relative_path


def convert_standardized_dataset_to_grayscale(
    input_root: Path,
    output_root: Path,
) -> None:
    """
    Convert the full standardized dataset into single-channel grayscale while preserving layout.

    Result:
    - same folder hierarchy under output_root/scenes
    - copied metadata under output_root/metadata
    - image paths in metadata remain valid because relative layout is unchanged
    """
    input_root = input_root.resolve()
    output_root = output_root.resolve()

    samples_csv_path = input_root / "metadata" / "samples.csv"
    if not samples_csv_path.is_file():
        raise FileNotFoundError(f"Missing samples.csv: {samples_csv_path}")

    output_root.mkdir(parents=True, exist_ok=True)
    copy_metadata_tree(input_root=input_root, output_root=output_root)

    for relative_path in iter_unique_image_paths(samples_csv_path=samples_csv_path):
        source_path = input_root / relative_path
        target_path = output_root / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(source_path) as image:
            gray_image = rgb_to_polarization_preserving_grayscale(image)
            save_kwargs = {"quality": 95} if target_path.suffix.lower() in {".jpg", ".jpeg"} else {}
            gray_image.save(target_path, **save_kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the standardized RGB polarization dataset into single-channel grayscale."
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default="DATA_STD",
        help="Path to the source standardized dataset root.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="DATA_STD_GRAY",
        help="Path to the output grayscale dataset root.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_standardized_dataset_to_grayscale(
        input_root=Path(args.input_root),
        output_root=Path(args.output_root),
    )
    summary = {
        "input_root": str(Path(args.input_root).resolve()),
        "output_root": str(Path(args.output_root).resolve()),
        "status": "completed",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
