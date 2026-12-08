from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class AuditStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    split TEXT NOT NULL,
                    sequence_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    yolo_model TEXT NOT NULL,
                    yolo_confidence REAL NOT NULL DEFAULT 0.25,
                    sam2_model TEXT NOT NULL,
                    tracker_config TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    frame_index INTEGER NOT NULL,
                    tracker_id INTEGER NOT NULL,
                    corrected_identity_id INTEGER NOT NULL,
                    bbox_json TEXT NOT NULL,
                    mask_artifact TEXT NOT NULL,
                    feedback_type TEXT NOT NULL DEFAULT 'identity_correction',
                    points_json TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            session_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(sessions)")
            }
            if "yolo_confidence" not in session_columns:
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN "
                    "yolo_confidence REAL NOT NULL DEFAULT 0.25"
                )
            feedback_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(feedback_events)")
            }
            if "feedback_type" not in feedback_columns:
                connection.execute(
                    "ALTER TABLE feedback_events ADD COLUMN "
                    "feedback_type TEXT NOT NULL DEFAULT 'identity_correction'"
                )
            if "points_json" not in feedback_columns:
                connection.execute(
                    "ALTER TABLE feedback_events ADD COLUMN points_json TEXT"
                )

    def record_session(
        self,
        session_id: str,
        split: str,
        sequence_id: str,
        mode: str,
        yolo_model: str,
        yolo_confidence: float,
        sam2_model: str,
        tracker_config: str,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    session_id, split, sequence_id, mode, yolo_model,
                    yolo_confidence, sam2_model, tracker_config, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    split,
                    sequence_id,
                    mode,
                    yolo_model,
                    yolo_confidence,
                    sam2_model,
                    tracker_config,
                    created_at,
                ),
            )

    def record_feedback(
        self,
        event_id: str,
        session_id: str,
        frame_index: int,
        tracker_id: int,
        corrected_identity_id: int,
        bbox: tuple[float, float, float, float],
        mask_artifact: Path,
        feedback_type: str = "identity_correction",
        points: list[dict[str, float | str]] | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO feedback_events (
                    event_id, session_id, frame_index, tracker_id,
                    corrected_identity_id, bbox_json, mask_artifact,
                    feedback_type, points_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    session_id,
                    frame_index,
                    tracker_id,
                    corrected_identity_id,
                    json.dumps(bbox),
                    str(mask_artifact),
                    feedback_type,
                    json.dumps(points) if points is not None else None,
                    "accepted",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection
