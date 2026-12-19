"""Upload exported ONNX model and training metrics to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def upload_to_huggingface(
    model_path: Path,
    metrics_path: Path | None,
    repo_id: str,
    token: str,
    path_in_repo: str = "models/best.onnx",
) -> str:
    try:
        from huggingface_hub import HfApi  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required. Install with: pip install -e '.[storage]'"
        ) from exc

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    api.upload_file(
        path_or_fileobj=str(model_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload ONNX model: {model_path.name}",
    )

    if metrics_path is not None and metrics_path.is_file():
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo="metrics/metrics.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload training metrics.json",
        )

    url = f"https://huggingface.co/{repo_id}/resolve/main/{path_in_repo}"
    print(f"[ColonyVision] Uploaded to Hugging Face Hub: {url}")
    return url


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv  # type: ignore[import-untyped]

        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Upload ONNX model & metrics to Hugging Face Hub.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/detect/colonyvision_yolo11n/weights/best.onnx"),
        help="Path to exported .onnx model.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("runs/detect/colonyvision_yolo11n/metrics.json"),
        help="Optional path to metrics.json.",
    )
    parser.add_argument("--path-in-repo", default="models/best.onnx")
    args = parser.parse_args(argv)

    token = os.getenv("HF_TOKEN", "").strip()
    repo_id = os.getenv("HF_REPO_ID", "").strip()
    if not token or not repo_id:
        raise RuntimeError("Missing HF_TOKEN or HF_REPO_ID in environment / .env file.")

    upload_to_huggingface(
        model_path=args.model,
        metrics_path=args.metrics,
        repo_id=repo_id,
        token=token,
        path_in_repo=args.path_in_repo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
