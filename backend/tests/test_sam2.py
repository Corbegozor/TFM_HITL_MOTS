from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.inference import InferenceError, UltralyticsSam2Segmenter


class FakeSamModel:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        mask = torch.ones((1, 8, 10), dtype=torch.uint8)
        return [SimpleNamespace(masks=SimpleNamespace(data=mask))]


def test_segment_points_passes_positive_and_negative_prompts() -> None:
    segmenter = UltralyticsSam2Segmenter.__new__(UltralyticsSam2Segmenter)
    segmenter.device = "cpu"
    segmenter.model = FakeSamModel()
    frame = np.zeros((8, 10, 3), dtype=np.uint8)

    mask = segmenter.segment_points(
        frame,
        points=[(2.0, 3.0), (4.0, 5.0)],
        labels=[1, 0],
    )

    assert mask.shape == (8, 10)
    assert np.all(mask == 1)
    assert segmenter.model.kwargs["points"] == [[[2.0, 3.0], [4.0, 5.0]]]
    assert segmenter.model.kwargs["labels"] == [[1, 0]]


def test_segment_points_requires_a_positive_point() -> None:
    segmenter = UltralyticsSam2Segmenter.__new__(UltralyticsSam2Segmenter)
    segmenter.device = "cpu"
    segmenter.model = FakeSamModel()
    frame = np.zeros((8, 10, 3), dtype=np.uint8)

    with pytest.raises(InferenceError, match="positive prompt point"):
        segmenter.segment_points(
            frame,
            points=[(4.0, 5.0)],
            labels=[0],
        )
