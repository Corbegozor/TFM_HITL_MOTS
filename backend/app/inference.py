from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import cv2
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker, STrack

from .config import Settings
from .identity import IdentityCorrectionError


class InferenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class RawDetection:
    tracker_id: int | None
    identity_id: int | None
    confidence: float
    bbox: tuple[float, float, float, float]
    mask: np.ndarray
    origin: Literal["yolo", "manual"] = "yolo"


class _IdentitySTrack(STrack):
    def __init__(self, xywh: np.ndarray, score: float, cls: Any) -> None:
        super().__init__(xywh, score, cls)
        self.identity_id: int | None = None


class FeedbackByteTracker(BYTETracker):
    track_class = _IdentitySTrack

    def __init__(self, args: Any) -> None:
        super().__init__(args)
        self._next_identity_id = 1
        self._used_identity_ids: set[int] = set()
        self._pending_lost_identity_corrections: dict[
            int, tuple[int, list[_IdentitySTrack]]
        ] = {}

    def initialize_track_identities(self) -> None:
        for track in self.tracked_stracks + self.lost_stracks:
            if not isinstance(track, _IdentitySTrack):
                raise RuntimeError("ByteTrack created an unsupported track type.")
            if track.identity_id is None:
                track.identity_id = self._allocate_identity_id()

    def identity_for_track(self, tracker_id: int) -> int:
        track = self._active_track(tracker_id)
        if track.identity_id is None:
            raise IdentityCorrectionError(
                f"Track {tracker_id} has no initialized identity."
            )
        return track.identity_id

    def validate_identity_correction(
        self, tracker_id: int, corrected_identity_id: int
    ) -> int:
        track = self._active_track(tracker_id)
        current_identity_id = track.identity_id
        if current_identity_id is None:
            raise IdentityCorrectionError(
                f"Track {tracker_id} has no initialized identity."
            )
        if corrected_identity_id < 1:
            raise IdentityCorrectionError("Identity IDs must be positive integers.")
        if corrected_identity_id == current_identity_id:
            raise IdentityCorrectionError(
                "The corrected ID must differ from the current identity."
            )

        if any(
            isinstance(other, _IdentitySTrack)
            and other is not track
            and other.identity_id == corrected_identity_id
            for other in self.tracked_stracks
        ):
            raise IdentityCorrectionError(
                f"Identity {corrected_identity_id} is already assigned to another "
                "active track."
            )
        return current_identity_id

    def correct_identity(
        self, tracker_id: int, corrected_identity_id: int
    ) -> int:
        previous_identity_id = self.validate_identity_correction(
            tracker_id, corrected_identity_id
        )
        track = self._active_track(tracker_id)
        displaced_tracks = [
            lost_track
            for lost_track in self.lost_stracks
            if isinstance(lost_track, _IdentitySTrack)
            and lost_track.identity_id == corrected_identity_id
        ]
        if displaced_tracks:
            self.lost_stracks = [
                lost_track
                for lost_track in self.lost_stracks
                if lost_track not in displaced_tracks
            ]
            self.removed_stracks.extend(displaced_tracks)
            self._pending_lost_identity_corrections[tracker_id] = (
                corrected_identity_id,
                displaced_tracks,
            )
        track.identity_id = corrected_identity_id
        self._used_identity_ids.add(corrected_identity_id)
        return previous_identity_id

    def commit_identity_correction(
        self, tracker_id: int, corrected_identity_id: int
    ) -> None:
        pending = self._pending_lost_identity_corrections.get(tracker_id)
        if pending is not None and pending[0] == corrected_identity_id:
            del self._pending_lost_identity_corrections[tracker_id]

    def rollback_identity_correction(
        self,
        tracker_id: int,
        corrected_identity_id: int,
        previous_identity_id: int,
    ) -> None:
        track = self._active_track(tracker_id)
        if track.identity_id != corrected_identity_id:
            raise IdentityCorrectionError(
                "The track identity changed before correction rollback."
            )
        track.identity_id = previous_identity_id
        pending = self._pending_lost_identity_corrections.pop(tracker_id, None)
        if pending is not None and pending[0] == corrected_identity_id:
            displaced_tracks = pending[1]
            self.removed_stracks = [
                removed_track
                for removed_track in self.removed_stracks
                if removed_track not in displaced_tracks
            ]
            self.lost_stracks.extend(displaced_tracks)

    def _active_track(self, tracker_id: int) -> _IdentitySTrack:
        for track in self.tracked_stracks:
            if (
                isinstance(track, _IdentitySTrack)
                and track.track_id == tracker_id
                and track.is_activated
            ):
                return track
        raise IdentityCorrectionError(
            f"Track {tracker_id} is not active in the latest frame."
        )

    def _allocate_identity_id(self) -> int:
        while self._next_identity_id in self._used_identity_ids:
            self._next_identity_id += 1
        identity_id = self._next_identity_id
        self._used_identity_ids.add(identity_id)
        self._next_identity_id += 1
        return identity_id

    def suggest_next_identity_id(self) -> int:
        identity_id = max(
            self._next_identity_id,
            max(self._used_identity_ids, default=0) + 1,
        )
        while identity_id in self._used_identity_ids:
            identity_id += 1
        return identity_id

    def validate_new_identity(self, identity_id: int) -> None:
        if identity_id < 1:
            raise IdentityCorrectionError("Identity IDs must be positive integers.")
        if identity_id in self._used_identity_ids:
            raise IdentityCorrectionError(
                f"Identity {identity_id} has already been used in this session."
            )

    def add_manual_track(
        self,
        bbox: tuple[float, float, float, float],
        identity_id: int,
        class_id: int,
    ) -> int:
        self.validate_new_identity(identity_id)
        if self.frame_id < 1:
            raise IdentityCorrectionError(
                "A frame must be processed before adding a manual track."
            )

        x1, y1, x2, y2 = bbox
        if not np.isfinite(bbox).all() or x2 <= x1 or y2 <= y1:
            raise IdentityCorrectionError("A manual track requires a non-empty box.")

        xywh = np.asarray(
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, -1],
            dtype=np.float32,
        )
        track = self.track_class(xywh, score=1.0, cls=class_id)
        track.next_id = self._ids.__next__
        track.activate(self.kalman_filter, self.frame_id)
        track.is_activated = True
        track.identity_id = identity_id
        self.tracked_stracks.append(track)
        self._used_identity_ids.add(identity_id)
        return track.track_id

    def remove_manual_track(self, tracker_id: int, identity_id: int) -> None:
        track = self._active_track(tracker_id)
        if track.identity_id != identity_id:
            raise IdentityCorrectionError(
                "The manual track identity changed before rollback."
            )
        self.tracked_stracks.remove(track)
        self._used_identity_ids.discard(identity_id)


class TrackerPredictor(Protocol):
    device: str

    def predict(self, frame: np.ndarray) -> list[RawDetection]: ...

    def suggest_next_identity_id(self) -> int: ...

    def validate_new_identity(self, identity_id: int) -> None: ...

    def add_manual_track(
        self,
        bbox: tuple[float, float, float, float],
        identity_id: int,
    ) -> int: ...

    def remove_manual_track(self, tracker_id: int, identity_id: int) -> None: ...

    def identity_for_track(self, tracker_id: int) -> int: ...

    def validate_identity_correction(
        self, tracker_id: int, corrected_identity_id: int
    ) -> int: ...

    def correct_identity(
        self, tracker_id: int, corrected_identity_id: int
    ) -> int: ...

    def commit_identity_correction(
        self, tracker_id: int, corrected_identity_id: int
    ) -> None: ...

    def rollback_identity_correction(
        self,
        tracker_id: int,
        corrected_identity_id: int,
        previous_identity_id: int,
    ) -> None: ...


class ObjectSegmenter(Protocol):
    device: str

    def segment(
        self, frame: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> np.ndarray: ...

    def segment_points(
        self,
        frame: np.ndarray,
        points: list[tuple[float, float]],
        labels: list[int],
    ) -> np.ndarray: ...


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested

    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def encode_overlay_png(
    mask: np.ndarray, color_rgb: tuple[int, int, int], alpha: int
) -> str:
    binary_mask = np.asarray(mask > 0, dtype=np.uint8)
    rgba = np.zeros((*binary_mask.shape, 4), dtype=np.uint8)
    red, green, blue = color_rgb
    rgba[binary_mask > 0] = (blue, green, red, alpha)
    success, encoded = cv2.imencode(".png", rgba)
    if not success:
        raise InferenceError("Could not encode a segmentation mask as PNG.")
    return base64.b64encode(encoded).decode("ascii")


def overlay_color(tracker_id: int | None, index: int) -> tuple[int, int, int]:
    value = tracker_id if tracker_id is not None else index + 1
    return (
        72 + (value * 67) % 160,
        72 + (value * 101) % 160,
        72 + (value * 149) % 160,
    )


class UltralyticsTrackerPredictor:
    def __init__(self, settings: Settings) -> None:
        try:
            from ultralytics import YOLO
            import torch
        except ImportError as exc:
            raise InferenceError(
                "YOLO inference dependencies are missing. Install the backend extras."
            ) from exc

        self.device = resolve_device(settings.device)
        self.confidence = settings.yolo_confidence
        if self.device == "0" and not torch.cuda.is_available():
            raise InferenceError("GPU device 0 was requested but CUDA is unavailable.")

        self.model = YOLO(settings.yolo_model)
        names = self.model.names
        name_items = names.items() if isinstance(names, dict) else enumerate(names)
        self.apple_class_ids = [
            int(class_id)
            for class_id, class_name in name_items
            if str(class_name).strip().casefold() == "apple"
        ]
        if not self.apple_class_ids:
            raise InferenceError(
                f"YOLO model {settings.yolo_model!r} has no 'apple' class. "
                "Choose or train a compatible segmentation checkpoint."
            )

        try:
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml

            tracker_data = YAML.load(check_yaml(settings.tracker_config))
            if tracker_data.get("tracker_type") != "bytetrack":
                raise InferenceError(
                    "The feedback POC requires a ByteTrack tracker configuration."
                )
            tracker_args = IterableSimpleNamespace(**tracker_data)
            tracker_args.device = self.device
            self.tracker = FeedbackByteTracker(args=tracker_args)
        except InferenceError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise InferenceError(
                f"Could not load ByteTrack configuration "
                f"{settings.tracker_config!r}."
            ) from exc

        self.tracker_config = settings.tracker_config

    def suggest_next_identity_id(self) -> int:
        return self.tracker.suggest_next_identity_id()

    def validate_new_identity(self, identity_id: int) -> None:
        self.tracker.validate_new_identity(identity_id)

    def add_manual_track(
        self,
        bbox: tuple[float, float, float, float],
        identity_id: int,
    ) -> int:
        return self.tracker.add_manual_track(
            bbox=bbox,
            identity_id=identity_id,
            class_id=self.apple_class_ids[0],
        )

    def remove_manual_track(self, tracker_id: int, identity_id: int) -> None:
        self.tracker.remove_manual_track(tracker_id, identity_id)

    def predict(self, frame: np.ndarray) -> list[RawDetection]:
        from ultralytics.engine.results import Boxes

        results = self.model.predict(
            source=frame,
            classes=self.apple_class_ids,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None:
            boxes = Boxes(
                np.empty((0, 6), dtype=np.float32), orig_shape=frame.shape[:2]
            )

        boxes = boxes.cpu().numpy()
        tracked_rows = self.tracker.update(boxes, frame)
        self.tracker.initialize_track_identities()
        if tracked_rows.size == 0:
            return []
        if result.masks is None:
            raise InferenceError(
                "The YOLO segmentation checkpoint returned detections without masks."
            )

        boxes_xyxy = boxes.xyxy
        confidences = boxes.conf
        masks = result.masks.data.cpu().numpy()
        height, width = frame.shape[:2]
        active_tracks = {
            track.track_id: track
            for track in self.tracker.tracked_stracks
            if isinstance(track, _IdentitySTrack) and track.is_activated
        }

        detections: list[RawDetection] = []
        for row in tracked_rows:
            tracker_id = int(row[4])
            detection_index = int(row[7])
            track = active_tracks.get(tracker_id)
            if track is None or track.identity_id is None:
                raise InferenceError(
                    "ByteTrack returned an active track without identity state."
                )
            if detection_index < 0 or detection_index >= len(boxes_xyxy):
                raise InferenceError(
                    "ByteTrack returned an invalid source detection index."
                )
            if detection_index >= len(masks):
                raise InferenceError(
                    "YOLO returned fewer masks than source detections."
                )

            mask = masks[detection_index]
            if mask.shape != (height, width):
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
            box = boxes_xyxy[detection_index]
            detections.append(
                RawDetection(
                    tracker_id=tracker_id,
                    identity_id=track.identity_id,
                    confidence=float(confidences[detection_index]),
                    bbox=tuple(float(value) for value in box),
                    mask=np.asarray(mask > 0, dtype=np.uint8),
                )
            )
        return detections


class UltralyticsSam2Segmenter:
    def __init__(self, settings: Settings) -> None:
        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise InferenceError(
                "SAM 2 dependencies are missing. Install the backend extras."
            ) from exc

        self.device = resolve_device(settings.device)
        self.model = SAM(settings.sam2_model)

    def segment(
        self, frame: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> np.ndarray:
        results = self.model(
            source=frame,
            bboxes=[list(bbox)],
            device=self.device,
            verbose=False,
        )
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            raise InferenceError("SAM 2 did not return a mask for the selected box.")

        mask = results[0].masks.data[0].cpu().numpy()
        height, width = frame.shape[:2]
        if mask.shape != (height, width):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        return np.asarray(mask > 0, dtype=np.uint8)

    def segment_points(
        self,
        frame: np.ndarray,
        points: list[tuple[float, float]],
        labels: list[int],
    ) -> np.ndarray:
        if not points or len(points) != len(labels):
            raise InferenceError("SAM 2 requires one label for every prompt point.")
        if 1 not in labels:
            raise InferenceError("SAM 2 requires at least one positive prompt point.")

        results = self.model(
            source=frame,
            points=[[list(point) for point in points]],
            labels=[labels],
            device=self.device,
            verbose=False,
        )
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            raise InferenceError("SAM 2 did not return a mask for the prompt points.")

        mask = results[0].masks.data[0].cpu().numpy()
        height, width = frame.shape[:2]
        if mask.shape != (height, width):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        return np.asarray(mask > 0, dtype=np.uint8)
