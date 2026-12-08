import numpy as np

from app.evaluation import DetectionMetrics, MaskPrediction, TrackingMetrics, match_masks


def _object_mask(
    shape: tuple[int, int], bounds: tuple[int, int, int, int]
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    x1, y1, x2, y2 = bounds
    mask[y1:y2, x1:x2] = 1
    return mask


def test_mask_matching_uses_instance_ids_and_iou_threshold() -> None:
    ground_truth = np.zeros((8, 8), dtype=np.uint16)
    ground_truth[1:4, 1:4] = 1001
    matching = _object_mask((8, 8), (1, 1, 4, 4))
    partial = _object_mask((8, 8), (2, 1, 5, 4))

    matches = match_masks(
        [
            MaskPrediction(confidence=0.9, mask=matching),
            MaskPrediction(confidence=0.8, mask=partial),
        ],
        ground_truth,
        iou_threshold=0.5,
    )

    assert matches == [(0, 1001, 1.0)]


def test_detector_metrics_apply_confidence_cutoff_and_report_recall() -> None:
    ground_truth = np.zeros((8, 8), dtype=np.uint16)
    ground_truth[1:4, 1:4] = 1001
    matching = _object_mask((8, 8), (1, 1, 4, 4))
    false_positive = _object_mask((8, 8), (5, 5, 7, 7))
    metrics = DetectionMetrics()

    metrics.add_frame(
        [
            MaskPrediction(confidence=0.8, mask=matching),
            MaskPrediction(confidence=0.2, mask=false_positive),
        ],
        ground_truth,
        confidence_threshold=0.25,
        iou_threshold=0.5,
    )

    result = metrics.as_dict()
    assert result["true_positives"] == 1
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["mean_matched_object_area_px"] == 9.0
    assert result["mean_missed_object_area_px"] == 0.0


def test_tracking_metrics_count_id_switches_fragments_and_idf1() -> None:
    ground_truth = np.zeros((8, 8), dtype=np.uint16)
    ground_truth[1:4, 1:4] = 1001
    mask = _object_mask((8, 8), (1, 1, 4, 4))
    metrics = TrackingMetrics()

    metrics.add_frame(
        [MaskPrediction(0.9, mask, track_id=8)], ground_truth, 0.5
    )
    metrics.add_frame([], ground_truth, 0.5)
    metrics.add_frame(
        [MaskPrediction(0.9, mask, track_id=9)], ground_truth, 0.5
    )

    result = metrics.as_dict()
    assert result["id_switches"] == 1
    assert result["fragments"] == 1
    assert result["object_frame_recall"] == 2 / 3
    assert result["idf1"] == 0.4
