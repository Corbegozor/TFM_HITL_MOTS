from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .dataset import DatasetError, DatasetRepository


def validate_dataset(dataset_root: Path) -> bool:
    repository = DatasetRepository(dataset_root)
    failures = 0
    sequence_count = 0

    for split in ("train", "testing"):
        sequences = repository.list_sequences(split)
        for sequence in sequences:
            sequence_count += 1
            try:
                pairs = repository.frame_instance_pairs(
                    split, sequence.sequence_id
                )
            except DatasetError as exc:
                print(f"ERROR {split}/{sequence.sequence_id}: {exc}")
                failures += 1
                continue

            class_ids: set[int] = set()
            sequence_error = False
            for image_path, mask_path in pairs:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    print(f"ERROR {split}/{sequence.sequence_id}: unreadable {image_path}")
                    sequence_error = True
                    continue
                if mask is None:
                    print(f"ERROR {split}/{sequence.sequence_id}: unreadable {mask_path}")
                    sequence_error = True
                    continue
                if mask.dtype != np.uint16:
                    print(
                        f"ERROR {split}/{sequence.sequence_id}: expected uint16 "
                        f"instance mask, got {mask.dtype} in {mask_path.name}"
                    )
                    sequence_error = True
                if mask.shape != image.shape[:2]:
                    print(
                        f"ERROR {split}/{sequence.sequence_id}: size mismatch in "
                        f"{image_path.name}: image={image.shape[:2]}, "
                        f"mask={mask.shape}"
                    )
                    sequence_error = True
                values = np.unique(mask)
                class_ids.update(int(value // 1000) for value in values if value)

            if sequence_error:
                failures += 1
            else:
                print(
                    f"OK {split}/{sequence.sequence_id}: "
                    f"{len(pairs)} frames, uint16 masks, class IDs={sorted(class_ids)}"
                )

    print(
        f"Validated {sequence_count} sequences; "
        f"{failures} sequence(s) need attention."
    )
    return failures == 0


def main() -> None:
    settings = Settings.from_environment()
    parser = argparse.ArgumentParser(
        description="Validate APPLE-MOTS image/instance-mask pairs."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=settings.dataset_root,
        help="APPLE-MOTS root containing train/ and testing/.",
    )
    args = parser.parse_args()
    if not validate_dataset(args.dataset_root):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
