from types import SimpleNamespace

import numpy as np
import pytest
from ultralytics.engine.results import Boxes

from app.identity import IdentityCorrectionError
from app.inference import FeedbackByteTracker


@pytest.fixture
def tracker() -> FeedbackByteTracker:
    args = SimpleNamespace(
        track_buffer=30,
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        match_thresh=0.8,
        fuse_score=True,
    )
    return FeedbackByteTracker(args)


def _boxes(rows: list[list[float]]) -> Boxes:
    data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    return Boxes(data, orig_shape=(100, 100))


def test_correction_persists_on_tracker_state_and_future_tracks_avoid_collision(
    tracker: FeedbackByteTracker,
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first_rows = tracker.update(
        _boxes([[10, 10, 30, 30, 0.9, 0]]).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    raw_track_id = int(first_rows[0, 4])

    tracker.correct_identity(raw_track_id, corrected_identity_id=2)

    tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [60, 60, 80, 80, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    later_rows = tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [60, 60, 80, 80, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()

    assert tracker.identity_for_track(raw_track_id) == 2
    new_track_id = next(
        int(row[4]) for row in later_rows if int(row[4]) != raw_track_id
    )
    assert new_track_id == 2
    assert tracker.identity_for_track(new_track_id) != 2
    assert tracker.identity_for_track(new_track_id) != raw_track_id


def test_rejects_identity_already_used_by_another_live_track(
    tracker: FeedbackByteTracker,
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [60, 60, 80, 80, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    active_ids = [track.track_id for track in tracker.tracked_stracks]

    with pytest.raises(IdentityCorrectionError):
        tracker.correct_identity(
            active_ids[0],
            corrected_identity_id=tracker.identity_for_track(active_ids[1]),
        )


def test_correction_reclaims_identity_from_lost_track_and_retires_old_track(
    tracker: FeedbackByteTracker,
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first_rows = tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [60, 60, 80, 80, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    current_track_id = int(first_rows[0, 4])
    lost_track_id = int(first_rows[1, 4])
    reclaimed_identity_id = tracker.identity_for_track(lost_track_id)

    tracker.update(
        _boxes([[10, 10, 30, 30, 0.9, 0]]).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    lost_track = next(
        track
        for track in tracker.lost_stracks
        if track.track_id == lost_track_id
    )

    tracker.correct_identity(current_track_id, reclaimed_identity_id)
    tracker.commit_identity_correction(current_track_id, reclaimed_identity_id)

    assert tracker.identity_for_track(current_track_id) == reclaimed_identity_id
    assert lost_track not in tracker.lost_stracks
    assert lost_track in tracker.removed_stracks

    tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [60, 60, 80, 80, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    assert sum(
        track.identity_id == reclaimed_identity_id
        for track in tracker.tracked_stracks
    ) == 1


def test_rolls_back_reclaimed_lost_identity(
    tracker: FeedbackByteTracker,
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first_rows = tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [60, 60, 80, 80, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    current_track_id = int(first_rows[0, 4])
    lost_track_id = int(first_rows[1, 4])
    previous_identity_id = tracker.identity_for_track(current_track_id)
    reclaimed_identity_id = tracker.identity_for_track(lost_track_id)

    tracker.update(
        _boxes([[10, 10, 30, 30, 0.9, 0]]).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()
    lost_track = next(
        track
        for track in tracker.lost_stracks
        if track.track_id == lost_track_id
    )

    tracker.correct_identity(current_track_id, reclaimed_identity_id)
    tracker.rollback_identity_correction(
        current_track_id, reclaimed_identity_id, previous_identity_id
    )

    assert tracker.identity_for_track(current_track_id) == previous_identity_id
    assert lost_track in tracker.lost_stracks
    assert lost_track not in tracker.removed_stracks


def test_manually_seeded_track_keeps_its_identity_when_yolo_detects_it(
    tracker: FeedbackByteTracker,
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tracker.update(
        _boxes([[10, 10, 30, 30, 0.9, 0]]).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()

    manual_tracker_id = tracker.add_manual_track(
        bbox=(50.0, 50.0, 70.0, 70.0),
        identity_id=9,
        class_id=0,
    )

    rows = tracker.update(
        _boxes(
            [
                [10, 10, 30, 30, 0.9, 0],
                [50, 50, 70, 70, 0.9, 0],
            ]
        ).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()

    assert tracker.identity_for_track(manual_tracker_id) == 9
    assert any(int(row[4]) == manual_tracker_id for row in rows)
    assert tracker.suggest_next_identity_id() == 10


def test_rejects_a_manual_identity_already_used_in_the_session(
    tracker: FeedbackByteTracker,
) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tracker.update(
        _boxes([[10, 10, 30, 30, 0.9, 0]]).cpu().numpy(),
        frame,
    )
    tracker.initialize_track_identities()

    with pytest.raises(IdentityCorrectionError):
        tracker.add_manual_track(
            bbox=(50.0, 50.0, 70.0, 70.0),
            identity_id=1,
            class_id=0,
        )
