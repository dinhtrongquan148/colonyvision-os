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


def verify_onnx_output(onnx_path: Path, imgsz: int = 640) -> list[int] | None:
    """Run a dummy [1, 3, imgsz, imgsz] inference with onnxruntime to verify YOLO11 output shape."""
    try:
        import numpy as np  # type: ignore[import-untyped]
        import onnxruntime as ort  # type: ignore[import-untyped]
    except ImportError:
        print("[ColonyVision] Skipping ONNXRuntime verification (onnxruntime/numpy not installed).")
        return None

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = session.run(None, {input_name: dummy})
    output_shape = [int(d) for d in outputs[0].shape]

    expected_640 = [1, 5, 8400]
    if imgsz == 640:
        if output_shape != expected_640:
            raise RuntimeError(
                f"Unexpected ONNX output shape {output_shape}; expected {expected_640} "
                "(YOLO11 single-class 'colony' layout for app/src/inference/detector.ts)."
            )
        print(f"[ColonyVision] ONNX output shape verified: {output_shape} (YOLO11 1-class OK)")
    else:
        print(f"[ColonyVision] ONNX output shape verified: {output_shape} (imgsz={imgsz})")

    return output_shape


def train_and_export(
    config_path: Path,
    *,
    data_override: Path | None = None,
    epochs_override: int | None = None,
    smoke_test: bool = False,
    output_dir: Path | None = None,
) -> Path:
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
    data_yaml = str(data_override.resolve()) if data_override is not None else str(cfg["data"])
    train_params = dict(cfg.get("train", {}))
    augment_params = dict(cfg.get("augment", {}))
    export_params = dict(cfg.get("export", {}))

    if smoke_test:
        train_params["epochs"] = 5
        train_params["imgsz"] = 640
        train_params["batch"] = 16
        print("[ColonyVision] SMOKE TEST mode enabled: epochs=5, imgsz=640, batch=16")

    if epochs_override is not None:
        train_params["epochs"] = int(epochs_override)

    if output_dir is not None:
        train_params["project"] = str(output_dir.resolve())
    else:
        # Resolve relative project path so Ultralytics 8.4+ does not double-prefix runs/detect/runs/detect
        train_params["project"] = str(Path(train_params.get("project", "runs/detect")).resolve())

    model = YOLO(model_name)
    results = model.train(data=data_yaml, **train_params, **augment_params)

    save_dir = Path(
        getattr(
            results,
            "save_dir",
            Path(train_params.get("project", "runs/detect")) / train_params.get("name", "train"),
        )
    )
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Expected trained weights not found at: {best_weights}")

    export_imgsz = int(export_params.get("imgsz", 640))
    export_opset = int(export_params.get("opset", 12))
    best_model = YOLO(str(best_weights))
    onnx_exported = best_model.export(
        format=export_params.get("format", "onnx"),
        opset=export_opset,
        imgsz=export_imgsz,
        simplify=bool(export_params.get("simplify", True)),
        dynamic=bool(export_params.get("dynamic", False)),
        half=bool(export_params.get("half", False)),
    )
    onnx_path = Path(str(onnx_exported))
    verified_shape = verify_onnx_output(onnx_path, imgsz=export_imgsz)

    metrics_payload = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "data_yaml": data_yaml,
        "smoke_test": smoke_test,
        "epochs": int(train_params.get("epochs", 0)),
        "model_base": model_name,
        "onnx_path": str(onnx_path),
        "opset": export_opset,
        "imgsz": export_imgsz,
        "verified_output_shape": verified_shape,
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
        "--data",
        type=Path,
        default=None,
        help="Optional override for dataset.yaml generated by colonyvision.data_prep.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for training epochs.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 5-epoch smoke test (imgsz=640, batch=16) to verify full train->ONNX loop.",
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
    train_and_export(
        args.config,
        data_override=args.data,
        epochs_override=args.epochs,
        smoke_test=args.smoke_test,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
