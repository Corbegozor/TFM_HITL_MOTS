import sqlite3
from pathlib import Path

from app.audit import AuditStore


def test_adds_confidence_column_to_existing_session_audit(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.sqlite3"
    with sqlite3.connect(audit_path) as connection:
        connection.execute(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                split TEXT NOT NULL,
                sequence_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                yolo_model TEXT NOT NULL,
                sam2_model TEXT NOT NULL,
                tracker_config TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

    audit = AuditStore(audit_path)
    audit.record_session(
        session_id="session-1",
        split="train",
        sequence_id="0001",
        mode="feedback",
        yolo_model="yolo-test.pt",
        yolo_confidence=0.05,
        sam2_model="sam2-test.pt",
        tracker_config="bytetrack.yaml",
    )

    with sqlite3.connect(audit_path) as connection:
        recorded_confidence = connection.execute(
            "SELECT yolo_confidence FROM sessions WHERE session_id = ?",
            ("session-1",),
        ).fetchone()
    assert recorded_confidence == (0.05,)


def test_adds_manual_instance_columns_to_existing_feedback_audit(
    tmp_path: Path,
) -> None:
    audit_path = tmp_path / "audit.sqlite3"
    with sqlite3.connect(audit_path) as connection:
        connection.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                split TEXT NOT NULL,
                sequence_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                yolo_model TEXT NOT NULL,
                sam2_model TEXT NOT NULL,
                tracker_config TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE feedback_events (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(session_id),
                frame_index INTEGER NOT NULL,
                tracker_id INTEGER NOT NULL,
                corrected_identity_id INTEGER NOT NULL,
                bbox_json TEXT NOT NULL,
                mask_artifact TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    audit = AuditStore(audit_path)
    audit.record_session(
        session_id="session-1",
        split="train",
        sequence_id="0001",
        mode="feedback",
        yolo_model="yolo-test.pt",
        yolo_confidence=0.05,
        sam2_model="sam2-test.pt",
        tracker_config="bytetrack.yaml",
    )
    audit.record_feedback(
        event_id="event-1",
        session_id="session-1",
        frame_index=3,
        tracker_id=12,
        corrected_identity_id=8,
        bbox=(1.0, 2.0, 10.0, 12.0),
        mask_artifact=tmp_path / "mask.png",
        feedback_type="manual_instance",
        points=[{"x": 4.0, "y": 5.0, "label": "positive"}],
    )

    with sqlite3.connect(audit_path) as connection:
        event = connection.execute(
            """
            SELECT feedback_type, points_json
            FROM feedback_events
            WHERE event_id = ?
            """,
            ("event-1",),
        ).fetchone()
    assert event == (
        "manual_instance",
        '[{"x": 4.0, "y": 5.0, "label": "positive"}]',
    )
