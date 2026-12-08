from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class SequenceInfo:
    split: str
    sequence_id: str
    frame_count: int


class DatasetRepository:
    _VALID_SPLITS = frozenset({"train", "testing"})
    _VALID_SEQUENCE_ID = re.compile(r"^\d{4}$")

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def list_sequences(self, split: str) -> list[SequenceInfo]:
        split_root = self._split_root(split)
        images_root = split_root / "images"
        if not images_root.is_dir():
            raise DatasetError(f"Image directory is missing: {images_root}")

        sequences: list[SequenceInfo] = []
        for sequence_dir in sorted(images_root.iterdir()):
            if not sequence_dir.is_dir() or not self._VALID_SEQUENCE_ID.fullmatch(
                sequence_dir.name
            ):
                continue
            frame_count = sum(
                1
                for path in sequence_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".png"
            )
            if frame_count:
                sequences.append(
                    SequenceInfo(split, sequence_dir.name, frame_count)
                )
        return sequences

    def frame_paths(self, split: str, sequence_id: str) -> list[Path]:
        if not self._VALID_SEQUENCE_ID.fullmatch(sequence_id):
            raise DatasetError("Sequence ID must contain exactly four digits.")

        sequence_dir = self._split_root(split) / "images" / sequence_id
        if not sequence_dir.is_dir():
            raise DatasetError(f"Sequence does not exist: {split}/{sequence_id}")

        paths = sorted(
            path
            for path in sequence_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".png"
        )
        if not paths:
            raise DatasetError(f"Sequence contains no PNG frames: {sequence_dir}")
        return paths

    def frame_instance_pairs(
        self, split: str, sequence_id: str
    ) -> list[tuple[Path, Path]]:
        image_paths = self.frame_paths(split, sequence_id)
        instances_dir = self._split_root(split) / "instances" / sequence_id
        if not instances_dir.is_dir():
            raise DatasetError(f"Instance directory is missing: {instances_dir}")

        instance_paths = {
            path.stem: path
            for path in instances_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".png"
        }
        image_paths_by_name = {path.stem: path for path in image_paths}
        missing_masks = sorted(image_paths_by_name.keys() - instance_paths.keys())
        orphaned_masks = sorted(instance_paths.keys() - image_paths_by_name.keys())
        if missing_masks or orphaned_masks:
            details = []
            if missing_masks:
                details.append(f"missing masks for frames {missing_masks}")
            if orphaned_masks:
                details.append(f"orphaned masks {orphaned_masks}")
            raise DatasetError(
                f"Image/instance frame names do not align for "
                f"{split}/{sequence_id}: {'; '.join(details)}."
            )

        return [
            (image_path, instance_paths[image_path.stem])
            for image_path in image_paths
        ]

    def frame_path(self, split: str, sequence_id: str, frame_index: int) -> Path:
        paths = self.frame_paths(split, sequence_id)
        if frame_index < 0 or frame_index >= len(paths):
            raise DatasetError(
                f"Frame index {frame_index} is outside 0..{len(paths) - 1}."
            )
        return paths[frame_index]

    def _split_root(self, split: str) -> Path:
        if split not in self._VALID_SPLITS:
            raise DatasetError(f"Unsupported split: {split}")
        split_root = (self.root / split).resolve()
        if not split_root.is_relative_to(self.root):
            raise DatasetError("Split path escapes the dataset root.")
        if not split_root.is_dir():
            raise DatasetError(f"Dataset split does not exist: {split_root}")
        return split_root
