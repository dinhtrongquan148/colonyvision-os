"""CLI trainer for YOLO11n colony detection and ONNX (opset=12) export.

Designed to run on cloud GPU environments (Google Colab / Kaggle) after
installing optional dependencies: `pip install -e ".[ml,storage]"`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML training configuration (lazy-imports PyYAML)."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required for training. Install cloud dependencies with: "
            'pip install -e ".[ml]"'
        ) from exc

    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {config_path}")
    return data


def train_and_export(config_path: Path, output_dir: Path | None = None) -> Path:
    """Train YOLO11n using the YAML config and export best.onnx (opset=12)."""
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed in this environment. "
            "Run training on Colab/Kaggle after `pip install -e '.[ml,storage]'`."
        ) from exc

    cfg = load_yaml_config(config_path)
    model_name = cfg.get("model", "yolo11n.pt")
    data_yaml = cfg["data"]
    train_params = dict(cfg.get("train", {}))
    augment_params = dict(cfg.get("augment", {}))
    export_params = dict(cfg.get("export", {}))

    if output_dir is not None:
        train_params["project"] = str(output_dir)

    model = YOLO(model_name)
    results = model.train(data=data_yaml, **train_params, **augment_params)

    save_dir = Path(getattr(results, "save_dir", Path(train_params.get("project", "runs/detect")) / train_params.get("name", "train")))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Expected trained weights not found at: {best_weights}")

    best_model = YOLO(str(best_weights))
    onnx_exported = best_model.export(
        format=export_params.get("format", "onnx"),
        opset=int(export_params.get("opset", 12)),
        imgsz=int(export_params.get("imgsz", 640)),
        simplify=bool(export_params.get("simplify", True)),
        dynamic=bool(export_params.get("dynamic", False)),
        half=bool(export_params.get("half", False)),
    )
    onnx_path = Path(str(onnx_exported))

    metrics_payload = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "model_base": model_name,
        "onnx_path": str(onnx_path),
        "opset": int(export_params.get("opset", 12)),
        "imgsz": int(export_params.get("imgsz", 640)),
        "metrics": getattr(results, "results_dict", {}),
    }
    metrics_file = save_dir / "metrics.json"
    metrics_file.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"[ColonyVision] ONNX exported successfully: {onnx_path}")
    print(f"[ColonyVision] Metrics saved to: {metrics_file}")
    return onnx_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m colonyvision.train",
        description="Train YOLO11n colony detector and export ONNX (opset=12).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_yolo11n.yaml"),
        help="Path to YAML training configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for training output project directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_and_export(args.config, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
