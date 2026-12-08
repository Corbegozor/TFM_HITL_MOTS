from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .inference import resolve_device


def train(
    model_path: str,
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    epochs: int,
    image_size: int,
    batch_size: int,
    device: str,
) -> Path:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"YOLO dataset YAML does not exist: {data_yaml}")
    if epochs < 1 or image_size < 1 or batch_size == 0 or batch_size < -1:
        raise ValueError("Invalid epochs, image size, or batch size.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO training dependencies are missing; install backend extras."
        ) from exc

    project_dir.mkdir(parents=True, exist_ok=True)
    run_dir = project_dir / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Training output already exists; choose a new run name: {run_dir}"
        )

    model = YOLO(model_path)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=False,
        patience=10,
        workers=0,
        seed=42,
        deterministic=True,
        cache=False,
    )
    best_checkpoint = run_dir / "weights" / "best.pt"
    if not best_checkpoint.is_file():
        raise RuntimeError(
            f"Training finished without producing the best checkpoint: "
            f"{best_checkpoint}"
        )
    return best_checkpoint


def main() -> None:
    settings = Settings.from_environment()
    parser = argparse.ArgumentParser(
        description="Fine-tune a YOLO-seg checkpoint offline on APPLE-MOTS."
    )
    parser.add_argument("--model", default=settings.yolo_model)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--project",
        type=Path,
        default=settings.artifact_root.parent / "training-runs",
    )
    parser.add_argument("--name", default="apple-mots-yolo26n-seg")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default=resolve_device(settings.device))
    args = parser.parse_args()
    best_checkpoint = train(
        model_path=args.model,
        data_yaml=args.data,
        project_dir=args.project,
        run_name=args.name,
        epochs=args.epochs,
        image_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
    )
    print(json.dumps({"best_checkpoint": str(best_checkpoint)}, indent=2))


if __name__ == "__main__":
    main()
