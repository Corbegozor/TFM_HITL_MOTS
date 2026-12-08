from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import Settings
from .dataset import DatasetError, DatasetRepository
from .evaluation import (
    DetectionMetrics,
    MaskPrediction,
    TrackingMetrics,
)
from .inference import FeedbackByteTracker, resolve_device
from .sessions import read_image


TRACKER_PROFILES = {
    "bytetrack-default": {},
    "bytetrack-relaxed": {
        "track_high_thresh": 0.04,
        "track_low_thresh": 0.01,
        "new_track_thresh": 0.04,
    },
    "bytetrack-low-confidence": {
        "track_high_thresh": 0.01,
        "track_low_thresh": 0.001,
        "new_track_thresh": 0.01,
    },
}


def _tracker_args(
    tracker_config: str, device: str, overrides: dict[str, float]
) -> Any:
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    data = deepcopy(YAML.load(check_yaml(tracker_config)))
    if data.get("tracker_type") != "bytetrack":
        raise ValueError("MOTS evaluation requires a ByteTrack YAML configuration.")
    data.update(overrides)
    args = IterableSimpleNamespace(**data)
    args.device = device
    return args


def _instance_masks(result: Any, image_shape: tuple[int, int]) -> list[np.ndarray]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    if result.masks is None:
        raise RuntimeError("The YOLO-seg checkpoint returned boxes without masks.")

    masks = result.masks.data.cpu().numpy()
    if len(masks) != len(result.boxes):
        raise RuntimeError("YOLO returned different counts of boxes and masks.")

    height, width = image_shape
    normalized_masks = []
    for mask in masks:
        if mask.shape != image_shape:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        normalized_masks.append(np.asarray(mask > 0, dtype=np.uint8))
    return normalized_masks


def evaluate(
    settings: Settings,
    split: str,
    sequence_ids: list[str] | None,
    confidence_thresholds: list[float],
    track_confidence: float,
    iou_threshold: float,
    image_size: int,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
        from ultralytics.engine.results import Boxes
    except ImportError as exc:
        raise RuntimeError(
            "YOLO evaluation dependencies are missing; install backend extras."
        ) from exc

    if not confidence_thresholds:
        raise ValueError("At least one confidence threshold is required.")
    if any(not 0 < value <= 1 for value in confidence_thresholds):
        raise ValueError("Confidence thresholds must be greater than 0 and at most 1.")
    if not 0 < track_confidence <= 1:
        raise ValueError("Track confidence must be greater than 0 and at most 1.")
    if image_size < 1:
        raise ValueError("Image size must be a positive integer.")

    repository = DatasetRepository(settings.dataset_root)
    available_sequences = repository.list_sequences(split)
    available_ids = {sequence.sequence_id for sequence in available_sequences}
    selected_ids = sequence_ids or sorted(available_ids)
    missing_ids = sorted(set(selected_ids) - available_ids)
    if missing_ids:
        raise DatasetError(
            f"Sequences are not available in split {split}: {missing_ids}"
        )

    device = resolve_device(settings.device)
    model = YOLO(settings.yolo_model)
    names = model.names
    name_items = names.items() if isinstance(names, dict) else enumerate(names)
    apple_class_ids = [
        int(class_id)
        for class_id, class_name in name_items
        if str(class_name).strip().casefold() == "apple"
    ]
    if not apple_class_ids:
        raise RuntimeError(
            f"YOLO model {settings.yolo_model!r} has no 'apple' class."
        )

    inference_confidence = min(min(confidence_thresholds), track_confidence)
    detection_metrics = {
        (sequence_id, threshold): DetectionMetrics()
        for sequence_id in selected_ids
        for threshold in confidence_thresholds
    }
    tracking_metrics = {
        (sequence_id, profile): TrackingMetrics()
        for sequence_id in selected_ids
        for profile in TRACKER_PROFILES
    }
    sequence_frame_counts: dict[str, int] = {}

    for sequence_id in selected_ids:
        pairs = repository.frame_instance_pairs(split, sequence_id)
        sequence_frame_counts[sequence_id] = len(pairs)
        print(
            f"Evaluating {split}/{sequence_id}: {len(pairs)} frames.",
            flush=True,
        )
        trackers = {
            profile: FeedbackByteTracker(
                _tracker_args(
                    settings.tracker_config,
                    device,
                    overrides,
                )
            )
            for profile, overrides in TRACKER_PROFILES.items()
        }

        for image_path, mask_path in pairs:
            image = read_image(image_path)
            ground_truth = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if ground_truth is None:
                raise RuntimeError(f"Could not read instance mask: {mask_path}")
            if ground_truth.dtype != np.uint16:
                raise RuntimeError(
                    f"Expected uint16 instance mask, got {ground_truth.dtype}: "
                    f"{mask_path}"
                )
            if ground_truth.shape != image.shape[:2]:
                raise RuntimeError(f"Image/mask dimensions differ: {image_path}")

            results = model.predict(
                source=image,
                classes=apple_class_ids,
                conf=inference_confidence,
                device=device,
                imgsz=image_size,
                verbose=False,
            )
            if not results:
                raise RuntimeError(f"YOLO returned no result for {image_path}")
            result = results[0]
            masks = _instance_masks(result, image.shape[:2])
            if result.boxes is None:
                box_data = np.empty((0, 6), dtype=np.float32)
            else:
                box_data = result.boxes.data.cpu().numpy()
            confidences = box_data[:, 4] if len(box_data) else np.empty((0,))
            predictions = [
                MaskPrediction(
                    confidence=float(confidence),
                    mask=mask,
                )
                for confidence, mask in zip(confidences, masks)
            ]

            for threshold in confidence_thresholds:
                detection_metrics[(sequence_id, threshold)].add_frame(
                    predictions,
                    ground_truth,
                    threshold,
                    iou_threshold,
                )

            selected_indices = np.flatnonzero(confidences >= track_confidence)
            track_boxes = Boxes(
                box_data[selected_indices],
                orig_shape=image.shape[:2],
            )
            for profile, tracker in trackers.items():
                track_rows = tracker.update(track_boxes, image)
                tracker.initialize_track_identities()
                tracked_predictions = []
                for row in track_rows:
                    track_id = int(row[4])
                    detection_index = int(row[7])
                    if detection_index < 0 or detection_index >= len(selected_indices):
                        raise RuntimeError(
                            "ByteTrack returned an invalid source detection index."
                        )
                    source_index = int(selected_indices[detection_index])
                    tracked_predictions.append(
                        MaskPrediction(
                            confidence=float(confidences[source_index]),
                            mask=masks[source_index],
                            track_id=track_id,
                        )
                    )
                tracking_metrics[(sequence_id, profile)].add_frame(
                    tracked_predictions,
                    ground_truth,
                    iou_threshold,
                )
        print(f"Finished {split}/{sequence_id}.", flush=True)

    return {
        "dataset_root": str(settings.dataset_root),
        "split": split,
        "model": settings.yolo_model,
        "image_size": image_size,
        "device": device,
        "sequences": selected_ids,
        "frames_per_sequence": sequence_frame_counts,
        "iou_threshold": iou_threshold,
        "inference_confidence_floor": inference_confidence,
        "track_confidence_floor": track_confidence,
        "tracker_configuration": settings.tracker_config,
        "detector": [
            {
                "sequence_id": sequence_id,
                "confidence_threshold": threshold,
                **detection_metrics[(sequence_id, threshold)].as_dict(),
            }
            for sequence_id in selected_ids
            for threshold in confidence_thresholds
        ],
        "tracking": [
            {
                "sequence_id": sequence_id,
                "profile": profile,
                **tracking_metrics[(sequence_id, profile)].as_dict(),
            }
            for sequence_id in selected_ids
            for profile in TRACKER_PROFILES
        ],
        "tracker_profiles": TRACKER_PROFILES,
    }


def main() -> None:
    settings = Settings.from_environment()
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate YOLO-seg masks separately from ByteTrack IDs using "
            "APPLE-MOTS instance masks."
        )
    )
    parser.add_argument("--split", choices=("train", "testing"), default="train")
    parser.add_argument("--model", default=settings.yolo_model)
    parser.add_argument(
        "--sequences",
        help="Comma-separated sequence IDs; defaults to all sequences in the split.",
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Required to evaluate the testing split; never use it for tuning.",
    )
    parser.add_argument(
        "--confidence-thresholds",
        default="0.01,0.025,0.05,0.1,0.15,0.25",
        help="Comma-separated YOLO thresholds for detector precision/recall.",
    )
    parser.add_argument("--track-confidence", type=float, default=0.05)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.split == "testing" and not args.final_test:
        parser.error("Use --final-test only for the final held-out evaluation.")

    sequence_ids = (
        [value.strip() for value in args.sequences.split(",") if value.strip()]
        if args.sequences
        else None
    )
    thresholds = [
        float(value.strip())
        for value in args.confidence_thresholds.split(",")
        if value.strip()
    ]
    settings = replace(settings, yolo_model=args.model)
    report = evaluate(
        settings=settings,
        split=args.split,
        sequence_ids=sequence_ids,
        confidence_thresholds=thresholds,
        track_confidence=args.track_confidence,
        iou_threshold=args.iou_threshold,
        image_size=args.imgsz,
    )
    encoded_report = json.dumps(report, indent=2)
    print(encoded_report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded_report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
