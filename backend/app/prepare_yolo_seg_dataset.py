from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .dataset import DatasetError, DatasetRepository


DEFAULT_TRAIN_SEQUENCES = ("0001", "0002", "0003", "0004")
DEFAULT_VALIDATION_SEQUENCES = ("0000", "0005")


def _convert_mask(
    mask: np.ndarray, class_id: int = 0
) -> tuple[list[str], int]:
    if mask.ndim != 2 or mask.dtype != np.uint16:
        raise ValueError("APPLE-MOTS instance masks must be 2D uint16 arrays.")

    height, width = mask.shape
    labels = []
    dropped_components = 0
    foreground_y, foreground_x = np.nonzero(mask)
    if not len(foreground_x):
        return labels, dropped_components

    encoded_ids, inverse = np.unique(
        mask[foreground_y, foreground_x], return_inverse=True
    )
    instance_count = len(encoded_ids)
    left = np.full(instance_count, width, dtype=np.int32)
    top = np.full(instance_count, height, dtype=np.int32)
    right = np.zeros(instance_count, dtype=np.int32)
    bottom = np.zeros(instance_count, dtype=np.int32)
    np.minimum.at(left, inverse, foreground_x)
    np.minimum.at(top, inverse, foreground_y)
    np.maximum.at(right, inverse, foreground_x)
    np.maximum.at(bottom, inverse, foreground_y)

    for instance_index, encoded_id in enumerate(encoded_ids):
        if int(encoded_id) // 1000 != 1:
            raise ValueError(
                f"Expected APPLE-MOTS class ID 1, got {int(encoded_id) // 1000}."
            )
        x1 = int(left[instance_index])
        y1 = int(top[instance_index])
        x2 = int(right[instance_index]) + 1
        y2 = int(bottom[instance_index]) + 1
        object_mask = np.asarray(
            mask[y1:y2, x1:x2] == encoded_id, dtype=np.uint8
        )
        contours, _ = cv2.findContours(
            object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        dropped_components += len(contours) - 1
        contour = max(contours, key=cv2.contourArea)
        points = contour.reshape(-1, 2) + np.asarray([x1, y1])
        if len(points) < 3 or cv2.contourArea(contour) <= 0:
            continue
        coordinates = [
            coordinate
            for x, y in points
            for coordinate in (x / width, y / height)
        ]
        labels.append(
            f"{class_id} "
            + " ".join(f"{coordinate:.6f}" for coordinate in coordinates)
        )
    return labels, dropped_components


def mask_to_yolo_segments(mask: np.ndarray, class_id: int = 0) -> list[str]:
    """Convert each instance to its largest outer contour for YOLO-seg."""
    labels, _ = _convert_mask(mask, class_id)
    return labels


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError as exc:
        print(
            f"Hard link unavailable for {source.name} ({exc}); copying image instead."
        )
        shutil.copy2(source, destination)


def prepare_dataset(
    dataset_root: Path,
    output_root: Path,
    train_sequences: list[str],
    validation_sequences: list[str],
) -> dict[str, int | str]:
    if set(train_sequences) & set(validation_sequences):
        raise ValueError("Training and validation sequences must be disjoint.")
    if not train_sequences or not validation_sequences:
        raise ValueError("Both training and validation sequences are required.")
    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists; choose a new path: {output_root}"
        )

    repository = DatasetRepository(dataset_root)
    available = {
        item.sequence_id for item in repository.list_sequences("train")
    }
    requested = set(train_sequences) | set(validation_sequences)
    missing = sorted(requested - available)
    if missing:
        raise DatasetError(
            f"APPLE-MOTS train sequences are missing: {missing}"
        )

    output_root.mkdir(parents=True)
    counts = {
        "train_frames": 0,
        "validation_frames": 0,
        "instances": 0,
        "dropped_disconnected_components": 0,
    }
    for yolo_split, sequence_ids in (
        ("train", train_sequences),
        ("val", validation_sequences),
    ):
        for sequence_id in sequence_ids:
            pairs = repository.frame_instance_pairs("train", sequence_id)
            for image_path, mask_path in pairs:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise OSError(f"Could not read APPLE-MOTS image: {image_path}")
                if mask is None:
                    raise OSError(f"Could not read APPLE-MOTS mask: {mask_path}")
                if image.shape[:2] != mask.shape or mask.dtype != np.uint16:
                    raise DatasetError(
                        f"Unexpected image/mask shape or mask dtype: {image_path}"
                    )

                image_destination = (
                    output_root / "images" / yolo_split / sequence_id / image_path.name
                )
                label_destination = (
                    output_root / "labels" / yolo_split / sequence_id
                    / f"{image_path.stem}.txt"
                )
                _link_or_copy(image_path, image_destination)
                labels, dropped_components = _convert_mask(mask)
                label_destination.parent.mkdir(parents=True, exist_ok=True)
                label_destination.write_text(
                    "\n".join(labels) + ("\n" if labels else ""),
                    encoding="utf-8",
                )
                counts["instances"] += len(labels)
                counts["dropped_disconnected_components"] += dropped_components
                count_key = (
                    "train_frames"
                    if yolo_split == "train"
                    else "validation_frames"
                )
                counts[count_key] += 1

    yaml_path = output_root / "apple_mots.yaml"
    yaml_root = str(output_root.resolve()).replace("\\", "/")
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {json.dumps(yaml_root)}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: apple",
                "",
            ]
        ),
        encoding="utf-8",
    )
    counts["yaml_path"] = str(yaml_path)
    return counts


def _sequence_argument(value: str) -> list[str]:
    return [sequence.strip() for sequence in value.split(",") if sequence.strip()]


def main() -> None:
    settings = Settings.from_environment()
    parser = argparse.ArgumentParser(
        description="Convert APPLE-MOTS uint16 masks to YOLO-seg labels."
    )
    parser.add_argument("--dataset-root", type=Path, default=settings.dataset_root)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.artifact_root.parent / "apple-mots-yolo-seg",
    )
    parser.add_argument(
        "--train-sequences",
        default=",".join(DEFAULT_TRAIN_SEQUENCES),
        help="Training sequence IDs from APPLE-MOTS train.",
    )
    parser.add_argument(
        "--validation-sequences",
        default=",".join(DEFAULT_VALIDATION_SEQUENCES),
        help="Validation sequence IDs from APPLE-MOTS train.",
    )
    args = parser.parse_args()
    result = prepare_dataset(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        train_sequences=_sequence_argument(args.train_sequences),
        validation_sequences=_sequence_argument(args.validation_sequences),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
