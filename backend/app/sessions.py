from __future__ import annotations

import math
import sqlite3
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from .audit import AuditStore
from .config import Settings
from .dataset import DatasetRepository
from .identity import (
    IdentityCorrection,
    IdentityCorrectionError,
    validate_correction,
)
from .inference import (
    InferenceError,
    ObjectSegmenter,
    RawDetection,
    TrackerPredictor,
    UltralyticsSam2Segmenter,
    UltralyticsTrackerPredictor,
    encode_overlay_png,
    overlay_color,
)


class SessionError(ValueError):
    pass


@dataclass(frozen=True)
class StoredDetection:
    tracker_id: int | None
    display_id: int | None
    confidence: float
    bbox: tuple[float, float, float, float]
    mask_overlay_png_base64: str
    origin: str


@dataclass(frozen=True)
class StoredFrame:
    frame_index: int
    width: int
    height: int
    inference_ms: float
    detections: tuple[StoredDetection, ...]


@dataclass(frozen=True)
class StoredFeedback:
    event_id: str
    frame_index: int
    tracker_id: int
    corrected_identity_id: int
    sam2_overlay_png_base64: str
    sam2_inference_ms: float


@dataclass
class PocSession:
    session_id: str
    split: str
    sequence_id: str
    mode: str
    frame_paths: list[Path]
    tracker: TrackerPredictor
    last_processed_frame: int = -1
    frames: dict[int, StoredFrame] = field(default_factory=dict)
    corrections: list[IdentityCorrection] = field(default_factory=list)
    feedback: list[StoredFeedback] = field(default_factory=list)
    segmenter: ObjectSegmenter | None = None
    lock: RLock = field(default_factory=RLock)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SessionError(f"Could not read frame: {path}")
    return image


class SessionManager:
    def __init__(
        self,
        settings: Settings,
        dataset: DatasetRepository,
        audit: AuditStore,
        tracker_factory=UltralyticsTrackerPredictor,
        segmenter_factory=UltralyticsSam2Segmenter,
    ) -> None:
        self.settings = settings
        self.dataset = dataset
        self.audit = audit
        self.tracker_factory = tracker_factory
        self.segmenter_factory = segmenter_factory
        self.sessions: dict[str, PocSession] = {}
        self._lock = RLock()

    def create(self, split: str, sequence_id: str, mode: str) -> PocSession:
        frame_paths = self.dataset.frame_paths(split, sequence_id)
        session_id = str(uuid.uuid4())
        tracker = self.tracker_factory(self.settings)
        session = PocSession(
            session_id=session_id,
            split=split,
            sequence_id=sequence_id,
            mode=mode,
            frame_paths=frame_paths,
            tracker=tracker,
        )
        self.audit.record_session(
            session_id=session_id,
            split=split,
            sequence_id=sequence_id,
            mode=mode,
            yolo_model=self.settings.yolo_model,
            yolo_confidence=self.settings.yolo_confidence,
            sam2_model=self.settings.sam2_model,
            tracker_config=self.settings.tracker_config,
        )
        with self._lock:
            self.sessions[session_id] = session
        return session

    def get(self, session_id: str) -> PocSession:
        with self._lock:
            session = self.sessions.get(session_id)
        if session is None:
            raise SessionError(f"Session does not exist: {session_id}")
        return session

    def advance(self, session_id: str) -> StoredFrame:
        session = self.get(session_id)
        with session.lock:
            next_index = session.last_processed_frame + 1
            if next_index >= len(session.frame_paths):
                raise SessionError("The sequence has no unprocessed frames.")
            image = read_image(session.frame_paths[next_index])
            started = time.perf_counter()
            detections = session.tracker.predict(image)
            inference_ms = (time.perf_counter() - started) * 1000
            height, width = image.shape[:2]
            stored = StoredFrame(
                frame_index=next_index,
                width=width,
                height=height,
                inference_ms=inference_ms,
                detections=tuple(
                    self._store_detection(detection, index)
                    for index, detection in enumerate(detections)
                ),
            )
            session.frames[next_index] = stored
            session.last_processed_frame = next_index
            return stored

    def get_frame(self, session_id: str, frame_index: int) -> StoredFrame:
        session = self.get(session_id)
        with session.lock:
            frame = session.frames.get(frame_index)
            if frame is None:
                raise SessionError("Frame has not been processed in this session.")
            return frame

    def add_feedback(
        self,
        session_id: str,
        frame_index: int,
        tracker_id: int,
        corrected_identity_id: int,
    ) -> StoredFeedback:
        session = self.get(session_id)
        with session.lock:
            if session.mode != "feedback":
                raise SessionError("Feedback is disabled in the control condition.")
            if frame_index != session.last_processed_frame:
                raise SessionError(
                    "Feedback can only be applied to the latest processed frame."
                )

            frame = session.frames.get(frame_index)
            if frame is None:
                raise SessionError("The selected frame has not been processed.")
            detection = next(
                (
                    item
                    for item in frame.detections
                    if item.tracker_id == tracker_id
                ),
                None,
            )
            if detection is None:
                raise SessionError(
                    f"Track {tracker_id} is not present in the selected frame."
                )

            try:
                current_identity_id = session.tracker.identity_for_track(tracker_id)
                correction = IdentityCorrection(
                    tracker_id=tracker_id,
                    corrected_id=corrected_identity_id,
                    effective_from_frame=frame_index,
                )
                validate_correction(correction, current_identity_id)
                session.tracker.validate_identity_correction(
                    tracker_id, corrected_identity_id
                )
            except IdentityCorrectionError as exc:
                raise SessionError(str(exc)) from exc

            image = read_image(session.frame_paths[frame_index])
            if session.segmenter is None:
                session.segmenter = self.segmenter_factory(self.settings)
            started = time.perf_counter()
            mask = session.segmenter.segment(image, detection.bbox)
            sam2_inference_ms = (time.perf_counter() - started) * 1000
            overlay = encode_overlay_png(mask, (255, 64, 190), alpha=150)
            event_id = str(uuid.uuid4())
            artifact_path = self._save_mask_artifact(
                session, event_id, mask
            )

            previous_identity_id = session.tracker.correct_identity(
                tracker_id, corrected_identity_id
            )
            try:
                self.audit.record_feedback(
                    event_id=event_id,
                    session_id=session_id,
                    frame_index=frame_index,
                    tracker_id=tracker_id,
                    corrected_identity_id=corrected_identity_id,
                    bbox=detection.bbox,
                    mask_artifact=artifact_path,
                )
            except sqlite3.Error:
                session.tracker.rollback_identity_correction(
                    tracker_id,
                    corrected_identity_id,
                    previous_identity_id,
                )
                raise
            session.tracker.commit_identity_correction(
                tracker_id, corrected_identity_id
            )

            session.corrections.append(correction)
            session.frames[frame_index] = replace(
                frame,
                detections=tuple(
                    replace(item, display_id=corrected_identity_id)
                    if item.tracker_id == tracker_id
                    else item
                    for item in frame.detections
                ),
            )
            feedback = StoredFeedback(
                event_id=event_id,
                frame_index=frame_index,
                tracker_id=tracker_id,
                corrected_identity_id=corrected_identity_id,
                sam2_overlay_png_base64=overlay,
                sam2_inference_ms=sam2_inference_ms,
            )
            session.feedback.append(feedback)
            return feedback

    def add_manual_instance(
        self,
        session_id: str,
        frame_index: int,
        identity_id: int,
        points: list[tuple[float, float, int]],
    ) -> StoredFeedback:
        session = self.get(session_id)
        with session.lock:
            if session.mode != "feedback":
                raise SessionError("Feedback is disabled in the control condition.")
            if frame_index != session.last_processed_frame:
                raise SessionError(
                    "A manual instance can only be added to the latest processed frame."
                )

            frame = session.frames.get(frame_index)
            if frame is None:
                raise SessionError("The selected frame has not been processed.")

            image = read_image(session.frame_paths[frame_index])
            height, width = image.shape[:2]
            if not points:
                raise SessionError("At least one prompt point is required.")
            if not any(label == 1 for _, _, label in points):
                raise SessionError("At least one positive prompt point is required.")
            for x, y, label in points:
                if (
                    not math.isfinite(x)
                    or not math.isfinite(y)
                    or x < 0
                    or y < 0
                    or x >= width
                    or y >= height
                ):
                    raise SessionError("Prompt points must lie inside the frame.")
                if label not in (0, 1):
                    raise SessionError("Prompt labels must be 0 or 1.")

            try:
                session.tracker.validate_new_identity(identity_id)
            except IdentityCorrectionError as exc:
                raise SessionError(str(exc)) from exc

            if session.segmenter is None:
                session.segmenter = self.segmenter_factory(self.settings)
            prompt_points = [(x, y) for x, y, _ in points]
            prompt_labels = [label for _, _, label in points]
            started = time.perf_counter()
            mask = session.segmenter.segment_points(
                image, prompt_points, prompt_labels
            )
            sam2_inference_ms = (time.perf_counter() - started) * 1000
            mask = np.asarray(mask > 0, dtype=np.uint8)
            if mask.shape != (height, width) or not np.any(mask):
                raise InferenceError(
                    "SAM 2 returned an empty mask or a mask with invalid dimensions."
                )

            rows, columns = np.nonzero(mask)
            bbox = (
                float(columns.min()),
                float(rows.min()),
                float(columns.max() + 1),
                float(rows.max() + 1),
            )
            event_id = str(uuid.uuid4())
            mask_overlay = encode_overlay_png(
                mask, overlay_color(identity_id, len(frame.detections)), alpha=105
            )
            sam2_overlay = encode_overlay_png(mask, (255, 64, 190), alpha=150)
            artifact_path = self._save_mask_artifact(session, event_id, mask)
            try:
                tracker_id = session.tracker.add_manual_track(bbox, identity_id)
            except IdentityCorrectionError as exc:
                artifact_path.unlink(missing_ok=True)
                raise SessionError(str(exc)) from exc

            stored_detection = StoredDetection(
                tracker_id=tracker_id,
                display_id=identity_id,
                confidence=1.0,
                bbox=bbox,
                mask_overlay_png_base64=mask_overlay,
                origin="manual",
            )
            point_records = [
                {
                    "x": x,
                    "y": y,
                    "label": "positive" if label == 1 else "negative",
                }
                for x, y, label in points
            ]
            try:
                self.audit.record_feedback(
                    event_id=event_id,
                    session_id=session_id,
                    frame_index=frame_index,
                    tracker_id=tracker_id,
                    corrected_identity_id=identity_id,
                    bbox=bbox,
                    mask_artifact=artifact_path,
                    feedback_type="manual_instance",
                    points=point_records,
                )
            except sqlite3.Error:
                session.tracker.remove_manual_track(tracker_id, identity_id)
                artifact_path.unlink(missing_ok=True)
                raise

            session.frames[frame_index] = replace(
                frame,
                detections=frame.detections + (stored_detection,),
            )
            feedback = StoredFeedback(
                event_id=event_id,
                frame_index=frame_index,
                tracker_id=tracker_id,
                corrected_identity_id=identity_id,
                sam2_overlay_png_base64=sam2_overlay,
                sam2_inference_ms=sam2_inference_ms,
            )
            session.feedback.append(feedback)
            return feedback

    def current_frame_result(self, session_id: str, frame_index: int) -> dict:
        session = self.get(session_id)
        with session.lock:
            stored = session.frames.get(frame_index)
            if stored is None:
                raise SessionError("Frame has not been processed in this session.")
            sam2_by_track = {
                item.tracker_id: item.sam2_overlay_png_base64
                for item in session.feedback
                if item.frame_index == frame_index
            }
            detections = []
            for detection in stored.detections:
                detections.append(
                    {
                        "tracker_id": detection.tracker_id,
                        "display_id": detection.display_id,
                        "confidence": detection.confidence,
                        "bbox": list(detection.bbox),
                        "origin": detection.origin,
                        "mask_overlay_png_base64": (
                            detection.mask_overlay_png_base64
                        ),
                        "sam2_overlay_png_base64": sam2_by_track.get(
                            detection.tracker_id
                        ),
                    }
                )
            return {
                "session_id": session.session_id,
                "split": session.split,
                "sequence_id": session.sequence_id,
                "frame_index": frame_index,
                "width": stored.width,
                "height": stored.height,
                "next_identity_id": session.tracker.suggest_next_identity_id(),
                "image_url": (
                    f"/api/sessions/{session.session_id}/frames/"
                    f"{frame_index}/image"
                ),
                "detections": detections,
                "inference_ms": stored.inference_ms,
            }

    def _store_detection(
        self, detection: RawDetection, index: int
    ) -> StoredDetection:
        color = overlay_color(detection.tracker_id, index)
        return StoredDetection(
            tracker_id=detection.tracker_id,
            display_id=detection.identity_id,
            confidence=detection.confidence,
            bbox=detection.bbox,
            mask_overlay_png_base64=encode_overlay_png(
                detection.mask, color, alpha=105
            ),
            origin=detection.origin,
        )

    def _save_mask_artifact(
        self, session: PocSession, event_id: str, mask: np.ndarray
    ) -> Path:
        output_dir = self.settings.artifact_root / session.session_id
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{event_id}_sam2.png"
        success = cv2.imwrite(str(path), np.asarray(mask > 0, dtype=np.uint8) * 255)
        if not success:
            raise InferenceError(f"Could not save SAM 2 mask artifact: {path}")
        return path
