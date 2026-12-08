from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    dataset_root: Path
    yolo_model: str
    yolo_confidence: float
    sam2_model: str
    tracker_config: str
    device: str
    audit_path: Path
    artifact_root: Path
    frontend_origin: str

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.yolo_confidence)
            or not 0 <= self.yolo_confidence <= 1
        ):
            raise ValueError("YOLO confidence must be a finite value between 0 and 1.")

    @classmethod
    def from_environment(cls) -> Settings:
        default_dataset = (
            REPOSITORY_ROOT.parent
            / "Knowledge"
            / "Source-of-truth"
            / "APPLE_MOTS"
            / "APPLE_MOTS"
        )
        return cls(
            dataset_root=Path(os.environ.get("POC_DATASET_ROOT", default_dataset)),
            yolo_model=os.environ.get("POC_YOLO_MODEL", "yolo26n-seg.pt"),
            yolo_confidence=float(
                os.environ.get("POC_YOLO_CONFIDENCE", "0.25")
            ),
            sam2_model=os.environ.get("POC_SAM2_MODEL", "sam2.1_t.pt"),
            tracker_config=os.environ.get("POC_TRACKER_CONFIG", "bytetrack.yaml"),
            device=os.environ.get("POC_DEVICE", "auto"),
            audit_path=Path(
                os.environ.get(
                    "POC_AUDIT_PATH",
                    REPOSITORY_ROOT / ".poc" / "audit.sqlite3",
                )
            ),
            artifact_root=Path(
                os.environ.get(
                    "POC_ARTIFACT_ROOT",
                    REPOSITORY_ROOT / ".poc" / "artifacts",
                )
            ),
            frontend_origin=os.environ.get(
                "POC_FRONTEND_ORIGIN", "http://localhost:5173"
            ),
        )
