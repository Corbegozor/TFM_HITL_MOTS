import sqlite3
from pathlib import Path

import cv2
import numpy as np

from app.audit import AuditStore
from app.config import Settings
from app.dataset import DatasetRepository
from app.identity import IdentityCorrectionError
from app.inference import RawDetection
from app.sessions import SessionManager


class FakeTracker:
    device = "cpu"

    def __init__(self) -> None:
        self.identity_id = 7
        self.manual_tracks: dict[int, tuple[int, tuple[float, float, float, float]]] = {}
        self.next_manual_tracker_id = 12

    def predict(self, frame: np.ndarray) -> list[RawDetection]:
        detections = [
            RawDetection(
                tracker_id=11,
                identity_id=self.identity_id,
                confidence=0.9,
                bbox=(10.0, 15.0, 20.0, 25.0),
                mask=np.ones(frame.shape[:2], dtype=np.uint8),
            )
        ]
        detections.extend(
            RawDetection(
                tracker_id=tracker_id,
                identity_id=identity_id,
                confidence=1.0,
                bbox=bbox,
                mask=np.ones(frame.shape[:2], dtype=np.uint8),
            )
            for tracker_id, (identity_id, bbox) in self.manual_tracks.items()
        )
        return detections

    def identity_for_track(self, tracker_id: int) -> int:
        if tracker_id == 11:
            return self.identity_id
        return self.manual_tracks[tracker_id][0]

    def validate_identity_correction(
        self, tracker_id: int, corrected_identity_id: int
    ) -> int:
        assert tracker_id == 11
        if corrected_identity_id == self.identity_id:
            raise IdentityCorrectionError("No identity change.")
        return self.identity_id

    def correct_identity(
        self, tracker_id: int, corrected_identity_id: int
    ) -> int:
        assert tracker_id == 11
        previous_identity_id = self.validate_identity_correction(
            tracker_id, corrected_identity_id
        )
        self.identity_id = corrected_identity_id
        return previous_identity_id

    def commit_identity_correction(
        self, tracker_id: int, corrected_identity_id: int
    ) -> None:
        assert tracker_id == 11

    def rollback_identity_correction(
        self,
        tracker_id: int,
        corrected_identity_id: int,
        previous_identity_id: int,
    ) -> None:
        assert tracker_id == 11
        assert self.identity_id == corrected_identity_id
        self.identity_id = previous_identity_id

    def suggest_next_identity_id(self) -> int:
        used = {self.identity_id}
        used.update(identity for identity, _ in self.manual_tracks.values())
        return max(used, default=0) + 1

    def validate_new_identity(self, identity_id: int) -> None:
        if identity_id < 1:
            raise IdentityCorrectionError("Identity IDs must be positive integers.")
        if identity_id == self.identity_id or any(
            identity_id == identity for identity, _ in self.manual_tracks.values()
        ):
            raise IdentityCorrectionError(
                f"Identity {identity_id} has already been used in this session."
            )

    def add_manual_track(
        self,
        bbox: tuple[float, float, float, float],
        identity_id: int,
    ) -> int:
        self.validate_new_identity(identity_id)
        tracker_id = self.next_manual_tracker_id
        self.next_manual_tracker_id += 1
        self.manual_tracks[tracker_id] = (identity_id, bbox)
        return tracker_id

    def remove_manual_track(self, tracker_id: int, identity_id: int) -> None:
        assert self.manual_tracks[tracker_id][0] == identity_id
        del self.manual_tracks[tracker_id]


class FakeSegmenter:
    device = "cpu"

    def __init__(self) -> None:
        self.prompt_boxes: list[tuple[float, float, float, float]] = []
        self.point_prompts: list[
            tuple[list[tuple[float, float]], list[int]]
        ] = []

    def segment(
        self, frame: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> np.ndarray:
        self.prompt_boxes.append(bbox)
        return np.ones(frame.shape[:2], dtype=np.uint8)

    def segment_points(
        self,
        frame: np.ndarray,
        points: list[tuple[float, float]],
        labels: list[int],
    ) -> np.ndarray:
        self.point_prompts.append((points, labels))
        return np.ones(frame.shape[:2], dtype=np.uint8)


def test_feedback_updates_current_and_future_identity_and_reuses_sam2(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    images_dir = dataset_root / "train" / "images" / "0001"
    images_dir.mkdir(parents=True)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    assert cv2.imwrite(str(images_dir / "000000.png"), frame)
    assert cv2.imwrite(str(images_dir / "000001.png"), frame)

    settings = Settings(
        dataset_root=dataset_root,
        yolo_model="yolo-test.pt",
        yolo_confidence=0.05,
        sam2_model="sam2-test.pt",
        tracker_config="bytetrack.yaml",
        device="cpu",
        audit_path=tmp_path / "audit.sqlite3",
        artifact_root=tmp_path / "artifacts",
        frontend_origin="http://localhost:5173",
    )
    tracker = FakeTracker()
    segmenters: list[FakeSegmenter] = []

    def create_segmenter(_: Settings) -> FakeSegmenter:
        segmenter = FakeSegmenter()
        segmenters.append(segmenter)
        return segmenter

    manager = SessionManager(
        settings,
        DatasetRepository(dataset_root),
        AuditStore(settings.audit_path),
        tracker_factory=lambda _: tracker,
        segmenter_factory=create_segmenter,
    )
    session = manager.create("train", "0001", "feedback")

    manager.advance(session.session_id)
    first = manager.current_frame_result(session.session_id, 0)
    assert first["detections"][0]["display_id"] == 7

    manager.add_feedback(session.session_id, 0, 11, 3)
    corrected = manager.current_frame_result(session.session_id, 0)
    assert corrected["detections"][0]["display_id"] == 3

    manager.advance(session.session_id)
    following = manager.current_frame_result(session.session_id, 1)
    assert following["detections"][0]["display_id"] == 3
    manager.add_feedback(session.session_id, 1, 11, 4)

    assert len(segmenters) == 1
    assert segmenters[0].prompt_boxes == [
        (10.0, 15.0, 20.0, 25.0),
        (10.0, 15.0, 20.0, 25.0),
    ]
    with sqlite3.connect(settings.audit_path) as connection:
        recorded_confidence = connection.execute(
            "SELECT yolo_confidence FROM sessions WHERE session_id = ?",
            (session.session_id,),
        ).fetchone()
    assert recorded_confidence == (0.05,)


def test_adds_missed_instance_and_keeps_identity_for_future_detection(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    images_dir = dataset_root / "train" / "images" / "0001"
    images_dir.mkdir(parents=True)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    assert cv2.imwrite(str(images_dir / "000000.png"), frame)
    assert cv2.imwrite(str(images_dir / "000001.png"), frame)

    settings = Settings(
        dataset_root=dataset_root,
        yolo_model="yolo-test.pt",
        yolo_confidence=0.05,
        sam2_model="sam2-test.pt",
        tracker_config="bytetrack.yaml",
        device="cpu",
        audit_path=tmp_path / "audit.sqlite3",
        artifact_root=tmp_path / "artifacts",
        frontend_origin="http://localhost:5173",
    )
    tracker = FakeTracker()
    segmenters: list[FakeSegmenter] = []

    def create_segmenter(_: Settings) -> FakeSegmenter:
        segmenter = FakeSegmenter()
        segmenters.append(segmenter)
        return segmenter

    manager = SessionManager(
        settings,
        DatasetRepository(dataset_root),
        AuditStore(settings.audit_path),
        tracker_factory=lambda _: tracker,
        segmenter_factory=create_segmenter,
    )
    session = manager.create("train", "0001", "feedback")
    manager.advance(session.session_id)

    feedback = manager.add_manual_instance(
        session_id=session.session_id,
        frame_index=0,
        identity_id=8,
        points=[(12.0, 15.0, 1), (18.0, 20.0, 0)],
    )

    current = manager.current_frame_result(session.session_id, 0)
    manual = next(item for item in current["detections"] if item["origin"] == "manual")
    assert manual["display_id"] == 8
    assert manual["sam2_overlay_png_base64"]
    assert current["next_identity_id"] == 9
    assert feedback.tracker_id == manual["tracker_id"]
    assert segmenters[0].point_prompts == [
        ([(12.0, 15.0), (18.0, 20.0)], [1, 0])
    ]

    manager.advance(session.session_id)
    following = manager.current_frame_result(session.session_id, 1)
    continued = next(
        item
        for item in following["detections"]
        if item["tracker_id"] == feedback.tracker_id
    )
    assert continued["display_id"] == 8
    assert continued["origin"] == "yolo"

    with sqlite3.connect(settings.audit_path) as connection:
        row = connection.execute(
            """
            SELECT feedback_type, points_json, mask_artifact
            FROM feedback_events
            WHERE event_id = ?
            """,
            (feedback.event_id,),
        ).fetchone()
    assert row is not None
    assert row[0] == "manual_instance"
    assert '"label": "positive"' in row[1]
    assert '"label": "negative"' in row[1]
    assert Path(row[2]).is_file()
