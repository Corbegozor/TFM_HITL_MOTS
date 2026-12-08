from pathlib import Path

import pytest

from app.dataset import DatasetError, DatasetRepository


def test_lists_sequences_and_orders_frames(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images" / "0002"
    images.mkdir(parents=True)
    (images / "000001.png").touch()
    (images / "000000.png").touch()

    repository = DatasetRepository(tmp_path)

    assert repository.list_sequences("train")[0].frame_count == 2
    assert [path.name for path in repository.frame_paths("train", "0002")] == [
        "000000.png",
        "000001.png",
    ]


def test_rejects_path_traversal_and_unknown_split(tmp_path: Path) -> None:
    (tmp_path / "train" / "images").mkdir(parents=True)
    repository = DatasetRepository(tmp_path)

    with pytest.raises(DatasetError):
        repository.frame_paths("train", "..")
    with pytest.raises(DatasetError):
        repository.list_sequences("validation")


def test_rejects_missing_frame(tmp_path: Path) -> None:
    (tmp_path / "testing" / "images" / "0001").mkdir(parents=True)
    repository = DatasetRepository(tmp_path)

    with pytest.raises(DatasetError):
        repository.frame_path("testing", "0001", 0)


def test_pairs_images_and_instance_masks_by_frame_name(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images" / "0002"
    instances = tmp_path / "train" / "instances" / "0002"
    images.mkdir(parents=True)
    instances.mkdir(parents=True)
    (images / "000001.png").touch()
    (images / "000000.png").touch()
    (instances / "000000.png").touch()
    (instances / "000001.png").touch()

    repository = DatasetRepository(tmp_path)

    assert [
        (image.name, mask.name)
        for image, mask in repository.frame_instance_pairs("train", "0002")
    ] == [
        ("000000.png", "000000.png"),
        ("000001.png", "000001.png"),
    ]


def test_reports_missing_and_orphaned_instance_masks(tmp_path: Path) -> None:
    images = tmp_path / "testing" / "images" / "0010"
    instances = tmp_path / "testing" / "instances" / "0010"
    images.mkdir(parents=True)
    instances.mkdir(parents=True)
    (images / "000095.png").touch()
    (instances / "000096.png").touch()

    repository = DatasetRepository(tmp_path)

    with pytest.raises(
        DatasetError,
        match=r"missing masks for frames \['000095'\].*orphaned masks \['000096'\]",
    ):
        repository.frame_instance_pairs("testing", "0010")
