from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SequenceItem(BaseModel):
    sequence_id: str
    frame_count: int


class SessionCreate(BaseModel):
    split: Literal["train", "testing"]
    sequence_id: str = Field(pattern=r"^\d{4}$")
    mode: Literal["control", "feedback"]


class SessionInfo(BaseModel):
    session_id: str
    split: str
    sequence_id: str
    mode: str
    frame_count: int
    last_processed_frame: int


class PointPrompt(BaseModel):
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    label: Literal["positive", "negative"]


class DetectionResult(BaseModel):
    tracker_id: int | None
    display_id: int | None
    confidence: float
    bbox: list[float]
    origin: Literal["yolo", "manual"]
    mask_overlay_png_base64: str | None
    sam2_overlay_png_base64: str | None = None


class FrameResult(BaseModel):
    session_id: str
    split: str
    sequence_id: str
    frame_index: int
    width: int
    height: int
    next_identity_id: int
    image_url: str
    detections: list[DetectionResult]
    inference_ms: float


class FeedbackCreate(BaseModel):
    frame_index: int = Field(ge=0)
    tracker_id: int = Field(ge=1)
    corrected_identity_id: int = Field(ge=1)


class FeedbackResult(BaseModel):
    event_id: str
    frame_index: int
    tracker_id: int
    corrected_identity_id: int
    status: Literal["accepted"]
    sam2_inference_ms: float
    frame: FrameResult


class ManualInstanceCreate(BaseModel):
    frame_index: int = Field(ge=0)
    identity_id: int = Field(ge=1)
    points: list[PointPrompt] = Field(min_length=1)


class ManualInstanceResult(BaseModel):
    event_id: str
    frame_index: int
    tracker_id: int
    identity_id: int
    status: Literal["accepted"]
    sam2_inference_ms: float
    frame: FrameResult


class HealthResult(BaseModel):
    status: Literal["ok", "dataset_unavailable"]
    dataset_root: str
    yolo_model: str
    yolo_confidence: float
    sam2_model: str
    tracker: str
    device: str
    gpu_name: str | None
