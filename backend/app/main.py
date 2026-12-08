from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .audit import AuditStore
from .config import Settings
from .dataset import DatasetError, DatasetRepository
from .inference import InferenceError, resolve_device
from .schemas import (
    FeedbackCreate,
    FeedbackResult,
    FrameResult,
    HealthResult,
    ManualInstanceCreate,
    ManualInstanceResult,
    SequenceItem,
    SessionCreate,
    SessionInfo,
)
from .sessions import SessionError, SessionManager

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or Settings.from_environment()
    dataset = DatasetRepository(app_settings.dataset_root)
    sessions = SessionManager(
        settings=app_settings,
        dataset=dataset,
        audit=AuditStore(app_settings.audit_path),
    )

    app = FastAPI(title="APPLE-MOTS HITL POC API", version="0.1.0")
    app.state.settings = app_settings
    app.state.dataset = dataset
    app.state.sessions = sessions
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            app_settings.frontend_origin,
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health", response_model=HealthResult)
    def health() -> HealthResult:
        data_available = app_settings.dataset_root.is_dir()
        gpu_name = None
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
        device = (
            resolve_device(app_settings.device)
            if app_settings.device == "auto"
            else app_settings.device
        )
        return HealthResult(
            status="ok" if data_available else "dataset_unavailable",
            dataset_root=str(app_settings.dataset_root),
            yolo_model=app_settings.yolo_model,
            yolo_confidence=app_settings.yolo_confidence,
            sam2_model=app_settings.sam2_model,
            tracker=app_settings.tracker_config,
            device=device,
            gpu_name=gpu_name,
        )

    @app.get("/api/sequences", response_model=list[SequenceItem])
    def list_sequences(split: str = "train") -> list[SequenceItem]:
        try:
            return [
                SequenceItem(
                    sequence_id=item.sequence_id,
                    frame_count=item.frame_count,
                )
                for item in dataset.list_sequences(split)
            ]
        except DatasetError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sessions", response_model=SessionInfo)
    def create_session(body: SessionCreate) -> SessionInfo:
        try:
            session = sessions.create(body.split, body.sequence_id, body.mode)
        except DatasetError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (InferenceError, OSError) as exc:
            logger.exception("Could not create session")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return SessionInfo(
            session_id=session.session_id,
            split=session.split,
            sequence_id=session.sequence_id,
            mode=session.mode,
            frame_count=len(session.frame_paths),
            last_processed_frame=session.last_processed_frame,
        )

    @app.get(
        "/api/sessions/{session_id}/frames/{frame_index}/image",
        response_class=FileResponse,
    )
    def get_frame_image(session_id: str, frame_index: int) -> FileResponse:
        try:
            session = sessions.get(session_id)
        except SessionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if frame_index < 0 or frame_index >= len(session.frame_paths):
            raise HTTPException(status_code=404, detail="Frame index does not exist.")
        path = session.frame_paths[frame_index]
        return FileResponse(path, media_type="image/png")

    @app.post(
        "/api/sessions/{session_id}/next",
        response_model=FrameResult,
    )
    def advance_session(session_id: str) -> FrameResult:
        try:
            stored = sessions.advance(session_id)
            return FrameResult(**sessions.current_frame_result(session_id, stored.frame_index))
        except SessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (InferenceError, OSError) as exc:
            logger.exception("Frame inference failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get(
        "/api/sessions/{session_id}/frames/{frame_index}",
        response_model=FrameResult,
    )
    def get_frame_prediction(session_id: str, frame_index: int) -> FrameResult:
        try:
            result = sessions.current_frame_result(session_id, frame_index)
            return FrameResult(**result)
        except SessionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(
        "/api/sessions/{session_id}/feedback",
        response_model=FeedbackResult,
    )
    def apply_feedback(session_id: str, body: FeedbackCreate) -> FeedbackResult:
        try:
            feedback = sessions.add_feedback(
                session_id=session_id,
                frame_index=body.frame_index,
                tracker_id=body.tracker_id,
                corrected_identity_id=body.corrected_identity_id,
            )
            frame = FrameResult(
                **sessions.current_frame_result(session_id, body.frame_index)
            )
            return FeedbackResult(
                event_id=feedback.event_id,
                frame_index=feedback.frame_index,
                tracker_id=feedback.tracker_id,
                corrected_identity_id=feedback.corrected_identity_id,
                status="accepted",
                sam2_inference_ms=feedback.sam2_inference_ms,
                frame=frame,
            )
        except SessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (InferenceError, OSError) as exc:
            logger.exception("Human feedback application failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post(
        "/api/sessions/{session_id}/instances",
        response_model=ManualInstanceResult,
    )
    def add_manual_instance(
        session_id: str, body: ManualInstanceCreate
    ) -> ManualInstanceResult:
        try:
            feedback = sessions.add_manual_instance(
                session_id=session_id,
                frame_index=body.frame_index,
                identity_id=body.identity_id,
                points=[
                    (
                        point.x,
                        point.y,
                        1 if point.label == "positive" else 0,
                    )
                    for point in body.points
                ],
            )
            frame = FrameResult(
                **sessions.current_frame_result(session_id, body.frame_index)
            )
            return ManualInstanceResult(
                event_id=feedback.event_id,
                frame_index=feedback.frame_index,
                tracker_id=feedback.tracker_id,
                identity_id=feedback.corrected_identity_id,
                status="accepted",
                sam2_inference_ms=feedback.sam2_inference_ms,
                frame=frame,
            )
        except SessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (InferenceError, OSError) as exc:
            logger.exception("Manual instance segmentation failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except sqlite3.Error as exc:
            logger.exception("Manual instance annotation could not be persisted")
            raise HTTPException(
                status_code=503,
                detail="Manual instance annotation could not be persisted.",
            ) from exc

    @app.get("/api/sessions/{session_id}", response_model=SessionInfo)
    def get_session(session_id: str) -> SessionInfo:
        try:
            session = sessions.get(session_id)
        except SessionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return SessionInfo(
            session_id=session.session_id,
            split=session.split,
            sequence_id=session.sequence_id,
            mode=session.mode,
            frame_count=len(session.frame_paths),
            last_processed_frame=session.last_processed_frame,
        )

    @app.get("/")
    def root() -> Response:
        return Response(
            content="APPLE-MOTS HITL POC API. Open /docs for the API schema.",
            media_type="text/plain",
        )

    return app


app = create_app()
