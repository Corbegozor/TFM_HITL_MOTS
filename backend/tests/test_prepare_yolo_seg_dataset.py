from pathlib import Path

import cv2
import numpy as np
import pytest

from app.prepare_yolo_seg_dataset import (
    mask_to_yolo_segments,
    prepare_dataset,
)


def test_converts_uint16_apple_instance_mask_to_normalized_polygon() -> None:
    mask = np.zeros((8, 8), dtype=np.uint16)
    mask[1:4, 1:4] = 1001

    labels = mask_to_yolo_segments(mask)

    assert len(labels) == 1
    fields = labels[0].split()
    assert fields[0] == "0"
    coordinates = [float(value) for value in fields[1:]]
    assert len(coordinates) >= 6
    assert all(0 <= value <= 1 for value in coordinates)


def test_rejects_non_uint16_or_non_apple_instance_masks() -> None:
    with pytest.raises(ValueError, match="2D uint16"):
        mask_to_yolo_segments(np.zeros((8, 8), dtype=np.uint8))

    mask = np.zeros((8, 8), dtype=np.uint16)
    mask[1:4, 1:4] = 2001
    with pytest.raises(ValueError, match="Expected APPLE-MOTS class ID 1"):
        mask_to_yolo_segments(mask)


def test_prepares_sequence_disjoint_yolo_dataset(tmp_path: Path) -> None:
    dataset_root = tmp_path / "source"
    for sequence_id in ("0000", "0001"):
        image_dir = dataset_root / "train" / "images" / sequence_id
        mask_dir = dataset_root / "train" / "instances" / sequence_id
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=np.uint16)
        mask[1:4, 1:4] = 1001
        assert cv2.imwrite(str(image_dir / "000000.png"), image)
        assert cv2.imwrite(str(mask_dir / "000000.png"), mask)

    output_root = tmp_path / "prepared"
    result = prepare_dataset(
        dataset_root,
        output_root,
        train_sequences=["0001"],
        validation_sequences=["0000"],
    )

    assert result["train_frames"] == 1
    assert result["validation_frames"] == 1
    assert (output_root / "labels" / "train" / "0001" / "000000.txt").is_file()
    assert (output_root / "labels" / "val" / "0000" / "000000.txt").is_file()
    assert "names:" in (output_root / "apple_mots.yaml").read_text(
        encoding="utf-8"
    )
