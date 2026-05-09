import csv
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


EXPECTED_FILES = {
    "0.jpg": "pol_000.jpg",
    "60.jpg": "pol_060.jpg",
    "120.jpg": "pol_120.jpg",
    "I.jpg": "intensity.jpg",
}


@dataclass
class RawSample:
    sample_dir: Path
    sample_name: str
    sample_index_raw: int
    ntu_raw: str
    ntu_value: Optional[float]
    is_clean_reference: bool


def find_source_root(project_root: Path) -> Path:
    """
    Find the raw data root.

    Returns:
        source_root: path to the original data directory
    """
    for name in ("DATA", "data"):
        candidate = project_root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not find a source data directory named DATA or data.")


def ensure_empty_output_root(output_root: Path) -> None:
    """
    Ensure the output directory does not exist before normalization.
    """
    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_root}. "
            "Please remove it manually before running again."
        )


def parse_scene_metadata(scene_name_raw: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Parse optional depth, distance, and liquid amount from a raw scene directory name.

    Args:
        scene_name_raw: original scene directory name

    Returns:
        depth_cm: optional float
        distance_cm: optional float
        liquid_ml: optional float
    """
    depth_match = re.search(r"depth(\d+(?:\.\d+)?)cm", scene_name_raw)
    distance_match = re.search(r"distance(\d+(?:-\d+)?(?:\.\d+)?)cm", scene_name_raw)
    liquid_match = re.search(r"(\d+(?:\.\d+)?)ml", scene_name_raw)

    depth_cm = float(depth_match.group(1)) if depth_match else None

    distance_cm = None
    if distance_match:
        distance_token = distance_match.group(1)
    else:
        remainder = scene_name_raw
        if depth_match:
            remainder = remainder.replace(depth_match.group(0), "", 1)
        fallback_distance_match = re.search(r"-(\d+(?:-\d+)?(?:\.\d+)?)cm(?:-|$)", remainder)
        distance_token = fallback_distance_match.group(1) if fallback_distance_match else None

    if distance_token is not None:
        if "-" in distance_token:
            left, right = distance_token.split("-", maxsplit=1)
            distance_cm = (float(left) + float(right)) / 2.0
        else:
            distance_cm = float(distance_token)

    liquid_ml = float(liquid_match.group(1)) if liquid_match else None
    return depth_cm, distance_cm, liquid_ml


def clean_numeric_token(token: str) -> str:
    """
    Make a malformed numeric token easier to parse as a float.
    """
    normalized = token.strip()
    while ".." in normalized:
        normalized = normalized.replace("..", ".")
    if normalized.endswith("."):
        normalized = normalized[:-1]
    return normalized


def parse_sample_name(sample_name: str) -> Tuple[int, str, Optional[float]]:
    """
    Parse the raw sample directory name.

    Args:
        sample_name: raw sample directory name such as 3-26.4NTU

    Returns:
        sample_index_raw: integer sample index
        ntu_raw: raw NTU token without the trailing NTU
        ntu_value: parsed float value when possible
    """
    prefix_match = re.match(r"^(\d+)-(.+?)NTU$", sample_name, flags=re.IGNORECASE)
    if not prefix_match:
        raise ValueError(f"Could not parse sample directory name: {sample_name}")

    sample_index_raw = int(prefix_match.group(1))
    ntu_raw = prefix_match.group(2)
    ntu_value = None

    numeric_token = clean_numeric_token(ntu_raw)
    try:
        ntu_value = float(numeric_token)
    except ValueError:
        number_match = re.search(r"\d+(?:\.\d+)?", numeric_token)
        if number_match:
            ntu_value = float(number_match.group(0))

    return sample_index_raw, ntu_raw, ntu_value


def collect_scene_samples(scene_dir: Path) -> List[RawSample]:
    """
    Collect and parse all sample directories under one scene.
    """
    raw_samples: List[RawSample] = []
    for sample_dir in sorted([path for path in scene_dir.iterdir() if path.is_dir()], key=lambda p: p.name):
        sample_index_raw, ntu_raw, ntu_value = parse_sample_name(sample_dir.name)

        raw_file_names = {file_path.name for file_path in sample_dir.iterdir() if file_path.is_file()}
        missing_files = sorted(set(EXPECTED_FILES.keys()) - raw_file_names)
        extra_files = sorted(raw_file_names - set(EXPECTED_FILES.keys()))

        if missing_files:
            raise FileNotFoundError(
                f"Sample directory is missing required files: {sample_dir}. Missing: {missing_files}"
            )
        if extra_files:
            raise ValueError(
                f"Sample directory contains unexpected files: {sample_dir}. Extra: {extra_files}"
            )

        raw_samples.append(
            RawSample(
                sample_dir=sample_dir,
                sample_name=sample_dir.name,
                sample_index_raw=sample_index_raw,
                ntu_raw=ntu_raw,
                ntu_value=ntu_value,
                is_clean_reference=(sample_index_raw == 0),
            )
        )

    return raw_samples


def copy_sample_files(raw_sample_dir: Path, std_sample_dir: Path) -> Dict[str, str]:
    """
    Copy one raw sample directory into the standardized layout.

    Returns:
        relative file paths keyed by standardized file name.
    """
    std_sample_dir.mkdir(parents=True, exist_ok=False)
    copied_paths: Dict[str, str] = {}

    for raw_name, std_name in EXPECTED_FILES.items():
        source_path = raw_sample_dir / raw_name
        target_path = std_sample_dir / std_name
        shutil.copy2(source_path, target_path)
        copied_paths[std_name] = str(target_path)

    return copied_paths


def write_csv(file_path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    """
    Write metadata rows to CSV.
    """
    with file_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(file_path: Path, rows: List[Dict[str, object]]) -> None:
    """
    Write metadata rows to JSON.
    """
    with file_path.open("w", encoding="utf-8") as file_obj:
        json.dump(rows, file_obj, indent=2, ensure_ascii=False)


def to_relative_path(path: Path, root: Path) -> str:
    """
    Convert a path into a slash-separated path relative to the standardized root.
    """
    return path.relative_to(root).as_posix()


def validate_output(
    source_root: Path,
    output_root: Path,
    scene_rows: List[Dict[str, object]],
    sample_rows: List[Dict[str, object]],
) -> None:
    """
    Validate the generated standardized dataset.
    """
    source_scene_count = len([path for path in source_root.iterdir() if path.is_dir()])
    output_scene_count = len([path for path in (output_root / "scenes").iterdir() if path.is_dir()])
    if source_scene_count != output_scene_count:
        raise AssertionError(
            f"Scene count mismatch. Source={source_scene_count}, output={output_scene_count}"
        )

    scene_ids = [str(row["scene_id"]) for row in scene_rows]
    if len(scene_ids) != len(set(scene_ids)):
        raise AssertionError("Duplicate scene_id detected in scenes metadata.")

    sample_ids = [str(row["sample_id"]) for row in sample_rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise AssertionError("Duplicate sample_id detected in samples metadata.")

    clean_sample_count = 0
    turbid_sample_count = 0
    for row in sample_rows:
        std_sample_dir = output_root / str(row["std_sample_dir"])
        if not std_sample_dir.is_dir():
            raise AssertionError(f"Missing standardized sample directory: {std_sample_dir}")

        expected_std_files = sorted(EXPECTED_FILES.values())
        actual_std_files = sorted(path.name for path in std_sample_dir.iterdir() if path.is_file())
        if actual_std_files != expected_std_files:
            raise AssertionError(
                f"Unexpected standardized file set for {std_sample_dir}: {actual_std_files}"
            )

        if bool(row["is_clean_reference"]):
            clean_sample_count += 1
        else:
            turbid_sample_count += 1
            target_clean_intensity_path = output_root / str(row["target_clean_intensity_path"])
            if not target_clean_intensity_path.is_file():
                raise AssertionError(
                    f"Missing clean intensity target for turbid sample: {target_clean_intensity_path}"
                )

    if clean_sample_count != source_scene_count:
        raise AssertionError(
            f"Expected one clean sample per scene, found {clean_sample_count} for {source_scene_count} scenes."
        )

    if turbid_sample_count <= 0:
        raise AssertionError("No turbid samples were generated.")


def normalize_dataset(project_root: Path) -> None:
    """
    Normalize the raw data tree into a standardized program-friendly layout.
    """
    source_root = find_source_root(project_root)
    output_root = project_root / "DATA_STD"
    ensure_empty_output_root(output_root)

    metadata_root = output_root / "metadata"
    scenes_root = output_root / "scenes"
    metadata_root.mkdir(parents=True, exist_ok=False)
    scenes_root.mkdir(parents=True, exist_ok=False)

    scene_rows: List[Dict[str, object]] = []
    sample_rows: List[Dict[str, object]] = []

    scene_dirs = sorted([path for path in source_root.iterdir() if path.is_dir()], key=lambda p: p.name.lower())

    for scene_number, scene_dir in enumerate(scene_dirs, start=1):
        scene_id = f"scene_{scene_number:03d}"
        scene_std_root = scenes_root / scene_id
        clean_root = scene_std_root / "clean"
        turbid_root = scene_std_root / "turbid"
        clean_root.mkdir(parents=True, exist_ok=False)
        turbid_root.mkdir(parents=True, exist_ok=False)

        depth_cm, distance_cm, liquid_ml = parse_scene_metadata(scene_dir.name)
        raw_samples = collect_scene_samples(scene_dir)
        raw_samples_sorted = sorted(
            raw_samples,
            key=lambda sample: (
                sample.sample_index_raw,
                sample.ntu_value if sample.ntu_value is not None else float("inf"),
                sample.sample_name.lower(),
            ),
        )

        clean_candidates = [sample for sample in raw_samples_sorted if sample.is_clean_reference]
        if len(clean_candidates) != 1:
            raise ValueError(
                f"Scene {scene_dir.name} must contain exactly one clean reference sample, "
                f"found {len(clean_candidates)}."
            )

        clean_sample = clean_candidates[0]
        clean_std_dir = clean_root / "sample_000"
        copy_sample_files(clean_sample.sample_dir, clean_std_dir)
        clean_intensity_relative = to_relative_path(clean_std_dir / "intensity.jpg", output_root)

        scene_rows.append(
            {
                "scene_id": scene_id,
                "scene_name_raw": scene_dir.name,
                "depth_cm": depth_cm,
                "distance_cm": distance_cm,
                "liquid_ml": liquid_ml,
                "clean_sample_raw_name": clean_sample.sample_name,
                "clean_sample_std_path": to_relative_path(clean_std_dir, output_root),
            }
        )

        sample_rows.append(
            {
                "scene_id": scene_id,
                "sample_id": f"{scene_id}_sample_000",
                "split_group": "",
                "is_clean_reference": True,
                "sample_index_raw": clean_sample.sample_index_raw,
                "sample_index_std": 0,
                "ntu_raw": clean_sample.ntu_raw,
                "ntu_value": clean_sample.ntu_value,
                "raw_sample_dir": scene_dir.name + "/" + clean_sample.sample_name,
                "std_sample_dir": to_relative_path(clean_std_dir, output_root),
                "pol_000_path": to_relative_path(clean_std_dir / "pol_000.jpg", output_root),
                "pol_060_path": to_relative_path(clean_std_dir / "pol_060.jpg", output_root),
                "pol_120_path": to_relative_path(clean_std_dir / "pol_120.jpg", output_root),
                "intensity_path": clean_intensity_relative,
                "target_clean_intensity_path": clean_intensity_relative,
            }
        )

        turbid_samples = [sample for sample in raw_samples_sorted if not sample.is_clean_reference]
        for turbid_offset, turbid_sample in enumerate(turbid_samples, start=1):
            sample_std_name = f"sample_{turbid_offset:03d}"
            turbid_std_dir = turbid_root / sample_std_name
            copy_sample_files(turbid_sample.sample_dir, turbid_std_dir)

            sample_rows.append(
                {
                    "scene_id": scene_id,
                    "sample_id": f"{scene_id}_{sample_std_name}",
                    "split_group": "",
                    "is_clean_reference": False,
                    "sample_index_raw": turbid_sample.sample_index_raw,
                    "sample_index_std": turbid_offset,
                    "ntu_raw": turbid_sample.ntu_raw,
                    "ntu_value": turbid_sample.ntu_value,
                    "raw_sample_dir": scene_dir.name + "/" + turbid_sample.sample_name,
                    "std_sample_dir": to_relative_path(turbid_std_dir, output_root),
                    "pol_000_path": to_relative_path(turbid_std_dir / "pol_000.jpg", output_root),
                    "pol_060_path": to_relative_path(turbid_std_dir / "pol_060.jpg", output_root),
                    "pol_120_path": to_relative_path(turbid_std_dir / "pol_120.jpg", output_root),
                    "intensity_path": to_relative_path(turbid_std_dir / "intensity.jpg", output_root),
                    "target_clean_intensity_path": clean_intensity_relative,
                }
            )

    scene_fieldnames = [
        "scene_id",
        "scene_name_raw",
        "depth_cm",
        "distance_cm",
        "liquid_ml",
        "clean_sample_raw_name",
        "clean_sample_std_path",
    ]
    sample_fieldnames = [
        "scene_id",
        "sample_id",
        "split_group",
        "is_clean_reference",
        "sample_index_raw",
        "sample_index_std",
        "ntu_raw",
        "ntu_value",
        "raw_sample_dir",
        "std_sample_dir",
        "pol_000_path",
        "pol_060_path",
        "pol_120_path",
        "intensity_path",
        "target_clean_intensity_path",
    ]

    write_csv(metadata_root / "scenes.csv", scene_rows, scene_fieldnames)
    write_json(metadata_root / "scenes.json", scene_rows)
    write_csv(metadata_root / "samples.csv", sample_rows, sample_fieldnames)
    write_json(metadata_root / "samples.json", sample_rows)

    validate_output(source_root, output_root, scene_rows, sample_rows)

    print(f"Source root: {source_root}")
    print(f"Output root: {output_root}")
    print(f"Scenes: {len(scene_rows)}")
    print(f"Samples: {len(sample_rows)}")
    print("Normalization complete.")


if __name__ == "__main__":
    normalize_dataset(project_root=Path(__file__).resolve().parents[1])
