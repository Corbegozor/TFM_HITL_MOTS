from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import lap
import numpy as np


@dataclass(frozen=True)
class MaskPrediction:
    confidence: float
    mask: np.ndarray
    track_id: int | None = None


def match_masks(
    predictions: list[MaskPrediction],
    ground_truth: np.ndarray,
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be greater than 0 and at most 1.")

    ground_truth_ids = [
        int(value) for value in np.unique(ground_truth) if int(value) != 0
    ]
    if not predictions or not ground_truth_ids:
        return []

    labels, areas = np.unique(ground_truth, return_counts=True)
    ground_truth_areas = {
        int(label): int(area)
        for label, area in zip(labels, areas)
        if int(label) != 0
    }
    ious = np.zeros((len(predictions), len(ground_truth_ids)), dtype=np.float64)
    ground_truth_columns = {
        object_id: index for index, object_id in enumerate(ground_truth_ids)
    }
    for prediction_index, prediction in enumerate(predictions):
        prediction_mask = np.asarray(prediction.mask, dtype=bool)
        if prediction_mask.shape != ground_truth.shape:
            prediction_mask = cv2.resize(
                prediction_mask.astype(np.uint8),
                (ground_truth.shape[1], ground_truth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        prediction_area = int(np.count_nonzero(prediction_mask))
        if prediction_area == 0:
            continue

        labels, intersections = np.unique(
            ground_truth[prediction_mask], return_counts=True
        )
        for label, intersection in zip(labels, intersections):
            object_id = int(label)
            if object_id == 0:
                continue
            union = prediction_area + ground_truth_areas[object_id] - int(
                intersection
            )
            ious[prediction_index, ground_truth_columns[object_id]] = (
                int(intersection) / union
            )

    _, assignments, _ = lap.lapjv(
        1.0 - ious,
        extend_cost=True,
        cost_limit=1.0 - iou_threshold + 1e-9,
    )
    return [
        (prediction_index, ground_truth_ids[ground_truth_index], float(ious[prediction_index, ground_truth_index]))
        for prediction_index, ground_truth_index in enumerate(assignments)
        if ground_truth_index >= 0
    ]


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


@dataclass
class DetectionMetrics:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    matched_iou_sum: float = 0.0
    matched_ground_truth_area_sum: int = 0
    missed_ground_truth_area_sum: int = 0
    matched_ground_truth_objects: int = 0
    missed_ground_truth_objects: int = 0

    def add_frame(
        self,
        predictions: list[MaskPrediction],
        ground_truth: np.ndarray,
        confidence_threshold: float,
        iou_threshold: float,
    ) -> None:
        selected = [
            prediction
            for prediction in predictions
            if prediction.confidence >= confidence_threshold
        ]
        matches = match_masks(selected, ground_truth, iou_threshold)
        labels, areas = np.unique(ground_truth, return_counts=True)
        ground_truth_areas = {
            int(label): int(area)
            for label, area in zip(labels, areas)
            if int(label) != 0
        }
        matched_ground_truth_ids = {match[1] for match in matches}
        missed_ground_truth_ids = (
            set(ground_truth_areas) - matched_ground_truth_ids
        )
        ground_truth_count = len(ground_truth_areas)
        self.true_positives += len(matches)
        self.false_positives += len(selected) - len(matches)
        self.false_negatives += ground_truth_count - len(matches)
        self.matched_iou_sum += sum(match[2] for match in matches)
        self.matched_ground_truth_objects += len(matched_ground_truth_ids)
        self.missed_ground_truth_objects += len(missed_ground_truth_ids)
        self.matched_ground_truth_area_sum += sum(
            ground_truth_areas[object_id] for object_id in matched_ground_truth_ids
        )
        self.missed_ground_truth_area_sum += sum(
            ground_truth_areas[object_id] for object_id in missed_ground_truth_ids
        )

    def as_dict(self) -> dict[str, int | float]:
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": _ratio(
                self.true_positives,
                self.true_positives + self.false_positives,
            ),
            "recall": _ratio(
                self.true_positives,
                self.true_positives + self.false_negatives,
            ),
            "mean_matched_mask_iou": _ratio(
                self.matched_iou_sum, self.true_positives
            ),
            "mean_matched_object_area_px": _ratio(
                self.matched_ground_truth_area_sum,
                self.matched_ground_truth_objects,
            ),
            "mean_missed_object_area_px": _ratio(
                self.missed_ground_truth_area_sum,
                self.missed_ground_truth_objects,
            ),
        }


@dataclass
class TrackingMetrics:
    ground_truth_detections: int = 0
    predicted_detections: int = 0
    matched_detections: int = 0
    id_switches: int = 0
    fragments: int = 0
    identity_matches: dict[tuple[int, int], int] = field(default_factory=dict)
    previous_tracks: dict[int, tuple[int, bool]] = field(default_factory=dict)

    def add_frame(
        self,
        predictions: list[MaskPrediction],
        ground_truth: np.ndarray,
        iou_threshold: float,
    ) -> None:
        matches = match_masks(predictions, ground_truth, iou_threshold)
        ground_truth_ids = {
            int(value) for value in np.unique(ground_truth) if int(value) != 0
        }
        self.ground_truth_detections += len(ground_truth_ids)
        self.predicted_detections += len(predictions)
        self.matched_detections += len(matches)

        current_tracks: dict[int, int] = {}
        for prediction_index, ground_truth_id, _ in matches:
            track_id = predictions[prediction_index].track_id
            if track_id is None:
                raise ValueError("Tracking metrics require a track ID per prediction.")
            current_tracks[ground_truth_id] = track_id
            key = (ground_truth_id, track_id)
            self.identity_matches[key] = self.identity_matches.get(key, 0) + 1

        for ground_truth_id in ground_truth_ids:
            previous = self.previous_tracks.get(ground_truth_id)
            current_track = current_tracks.get(ground_truth_id)
            if previous is not None and current_track is None:
                self.previous_tracks[ground_truth_id] = (previous[0], True)
            elif previous is not None and current_track is not None:
                previous_track, had_gap = previous
                if current_track != previous_track:
                    self.id_switches += 1
                if had_gap:
                    self.fragments += 1
                self.previous_tracks[ground_truth_id] = (current_track, False)
            elif current_track is not None:
                self.previous_tracks[ground_truth_id] = (current_track, False)

    def as_dict(self) -> dict[str, int | float]:
        ground_truth_ids = sorted(
            {ground_truth_id for ground_truth_id, _ in self.identity_matches}
        )
        track_ids = sorted({track_id for _, track_id in self.identity_matches})
        identity_true_positives = 0
        if ground_truth_ids and track_ids:
            identity_counts = np.zeros(
                (len(ground_truth_ids), len(track_ids)), dtype=np.float64
            )
            gt_rows = {
                ground_truth_id: index
                for index, ground_truth_id in enumerate(ground_truth_ids)
            }
            track_columns = {
                track_id: index for index, track_id in enumerate(track_ids)
            }
            for (ground_truth_id, track_id), count in self.identity_matches.items():
                identity_counts[gt_rows[ground_truth_id], track_columns[track_id]] = count
            maximum = float(identity_counts.max())
            _, assignments, _ = lap.lapjv(
                maximum - identity_counts,
                extend_cost=True,
            )
            identity_true_positives = sum(
                int(identity_counts[row, column])
                for row, column in enumerate(assignments)
                if column >= 0
            )

        identity_false_positives = (
            self.predicted_detections - identity_true_positives
        )
        identity_false_negatives = (
            self.ground_truth_detections - identity_true_positives
        )
        return {
            "ground_truth_detections": self.ground_truth_detections,
            "predicted_detections": self.predicted_detections,
            "matched_detections": self.matched_detections,
            "object_frame_recall": _ratio(
                self.matched_detections, self.ground_truth_detections
            ),
            "id_switches": self.id_switches,
            "fragments": self.fragments,
            "idf1": _ratio(
                2 * identity_true_positives,
                2 * identity_true_positives
                + identity_false_positives
                + identity_false_negatives,
            ),
        }
