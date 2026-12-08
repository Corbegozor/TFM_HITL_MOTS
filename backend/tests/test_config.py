from pathlib import Path

import pytest

from app.config import REPOSITORY_ROOT, Settings


def test_rejects_yolo_confidence_outside_supported_range(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Settings(
            dataset_root=tmp_path,
            yolo_model="yolo-test.pt",
            yolo_confidence=1.1,
            sam2_model="sam2-test.pt",
            tracker_config="bytetrack.yaml",
            device="cpu",
            audit_path=tmp_path / "audit.sqlite3",
            artifact_root=tmp_path / "artifacts",
            frontend_origin="http://localhost:5173",
        )


def test_default_local_paths_are_relative_to_repository_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "POC_DATASET_ROOT",
        "POC_AUDIT_PATH",
        "POC_ARTIFACT_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.from_environment()

    assert settings.dataset_root == (
        REPOSITORY_ROOT.parent
        / "Knowledge"
        / "Source-of-truth"
        / "APPLE_MOTS"
        / "APPLE_MOTS"
    )
    assert settings.audit_path == REPOSITORY_ROOT / ".poc" / "audit.sqlite3"
    assert settings.artifact_root == REPOSITORY_ROOT / ".poc" / "artifacts"
