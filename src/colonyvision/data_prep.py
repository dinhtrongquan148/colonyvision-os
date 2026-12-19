"""Dataset normalization scaffold for converting annotations to YOLO format.

Uses only Python standard library so it can be validated locally without
installing heavy computer vision packages. Actual dataset files must only be
downloaded and processed in cloud compute environments (Colab / Kaggle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
from typing import Iterable


def create_yolo_layout(output_root: Path) -> None:
    """Create standard YOLO directory layout: images/{train,val,test}, labels/{train,val,test}."""
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def coco_bbox_to_yolo(
    bbox: Iterable[float],
    image_width: int,
    image_height: int,
    class_id: int = 0,
) -> str:
    """Convert COCO [x_min, y_min, width, height] to YOLO 'class cx cy w h'."""
    x_min, y_min, box_w, box_h = [float(v) for v in bbox]
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive integers.")
    cx = clamp01((x_min + box_w / 2.0) / image_width)
    cy = clamp01((y_min + box_h / 2.0) / image_height)
    nw = clamp01(box_w / image_width)
    nh = clamp01(box_h / image_height)
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def convert_coco_to_yolo(
    coco_json_path: Path,
    images_dir: Path,
    output_root: Path,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    """Convert a single-class colony COCO JSON annotation file into YOLO splits."""
    if train_ratio <= 0 or val_ratio < 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    with coco_json_path.open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    create_yolo_layout(output_root)

    images = list(coco.get("images", []))
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    rng = random.Random(seed)
    rng.shuffle(images)

    n_total = len(images)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    counts = {"train": 0, "val": 0, "test": 0}
    for idx, img_info in enumerate(images):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"

        file_name = Path(img_info["file_name"]).name
        src_image = images_dir / file_name
        if not src_image.is_file():
            continue

        dst_image = output_root / "images" / split / file_name
        shutil.copy2(src_image, dst_image)

        img_w = int(img_info["width"])
        img_h = int(img_info["height"])
        anns = annotations_by_image.get(int(img_info["id"]), [])
        yolo_lines = [
            coco_bbox_to_yolo(ann["bbox"], img_w, img_h, class_id=0)
            for ann in anns
            if "bbox" in ann
        ]

        label_file = output_root / "labels" / split / f"{dst_image.stem}.txt"
        label_file.write_text("\n".join(yolo_lines), encoding="utf-8")
        counts[split] += 1

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m colonyvision.data_prep",
        description="Convert COCO colony dataset into YOLO directory structure.",
    )
    parser.add_argument("--coco-json", type=Path, required=True, help="Path to COCO JSON file.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory of raw images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output YOLO dataset root.")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    counts = convert_coco_to_yolo(
        coco_json_path=args.coco_json,
        images_dir=args.images_dir,
        output_root=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"[ColonyVision] Prepared YOLO dataset at {args.output_dir}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
