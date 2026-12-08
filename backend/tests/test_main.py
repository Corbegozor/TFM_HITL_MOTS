import asyncio
from pathlib import Path

import httpx
import pytest

from app.config import Settings


def test_manual_instance_endpoint_accepts_point_prompt_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POC_AUDIT_PATH", str(tmp_path / "import-audit.sqlite3"))
    monkeypatch.setenv("POC_ARTIFACT_ROOT", str(tmp_path / "import-artifacts"))
    from app.main import create_app

    settings = Settings(
        dataset_root=tmp_path / "dataset",
        yolo_model="yolo-test.pt",
        yolo_confidence=0.05,
        sam2_model="sam2-test.pt",
        tracker_config="bytetrack.yaml",
        device="cpu",
        audit_path=tmp_path / "audit.sqlite3",
        artifact_root=tmp_path / "artifacts",
        frontend_origin="http://localhost:5173",
    )

    async def post_manual_instance() -> httpx.Response:
        transport = httpx.ASGITransport(app=create_app(settings))
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/api/sessions/missing/instances",
                json={
                    "frame_index": 0,
                    "identity_id": 8,
                    "points": [
                        {"x": 12, "y": 15, "label": "positive"},
                        {"x": 18, "y": 20, "label": "negative"},
                    ],
                },
            )

    response = asyncio.run(post_manual_instance())

    assert response.status_code == 409
    assert response.json()["detail"] == "Session does not exist: missing"
