"""Unit tests for Makrai dataset preparation pipeline (stdlib only, offline)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from colonyvision.data_prep import (
    extract_species_id,
    normalize_yolo_label_lines,
    prepare_makrai_dataset,
)


class TestDataPrep(unittest.TestCase):
    def test_extract_species_id(self) -> None:
        self.assertEqual(extract_species_id("sp21_img04.jpg"), "sp21")
        self.assertEqual(extract_species_id("SP01-plate9.PNG"), "sp01")
        self.assertEqual(extract_species_id("plate_misc_01.jpg"), "unknown")

    def test_normalize_yolo_label_lines_merges_class_clamps_and_drops_invalid(self) -> None:
        raw_lines = [
            "5 0.5 0.5 0.1 0.1",           # valid multi-class -> class 0
            "23 1.2 -0.1 0.2 1.5",         # valid but out-of-bounds -> clamped to [0, 1]
            "12 0.3 0.4 0.0 0.2",          # invalid w <= 0 -> dropped
            "7 0.3 0.4 0.2 -0.05",         # invalid h <= 0 -> dropped
            "bad line",                    # malformed -> dropped
            "",                            # blank -> ignored
        ]
        clean, dropped = normalize_yolo_label_lines(raw_lines)
        self.assertEqual(dropped, 3)
        self.assertEqual(len(clean), 2)
        self.assertEqual(clean[0], "0 0.500000 0.500000 0.100000 0.100000")
        self.assertEqual(clean[1], "0 1.000000 0.000000 0.200000 1.000000")

    def test_prepare_makrai_yolo_stratified_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "out_yolo"
            (raw_dir / "images").mkdir(parents=True)
            (raw_dir / "labels").mkdir(parents=True)

            # Create 6 synthetic images across 2 species (3 each)
            image_specs = [
                ("sp01_img01.jpg", ["5 0.25 0.30 0.08 0.09", "12 0.70 0.80 0.00 0.05"]),
                ("sp01_img02.jpg", ["19 0.40 0.50 0.10 0.10"]),
                ("sp01_img03.jpg", ["23 1.15 -0.05 0.12 0.14"]),
                ("sp02_img01.jpg", ["3 0.50 0.50 0.06 0.06"]),
                ("sp02_img02.jpg", ["14 0.60 0.40 0.07 0.08"]),
                ("sp02_img03.jpg", ["8 0.20 0.75 0.09 0.09"]),
            ]

            for fname, lines in image_specs:
                (raw_dir / "images" / fname).write_bytes(b"\xff\xd8\xff\xd9")
                stem = Path(fname).stem
                (raw_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

            summary = prepare_makrai_dataset(
                output_root=out_dir,
                raw_dir=raw_dir,
                train_ratio=0.8,
                val_ratio=0.1,
                seed=42,
            )

            self.assertEqual(summary["source_format"], "yolo")
            self.assertEqual(summary["num_species"], 2)
            self.assertEqual(sum(summary["images"].values()), 6)
            self.assertEqual(summary["dropped_boxes"], 1)
            self.assertEqual(sum(summary["boxes"].values()), 6)

            # Each species has 3 images -> stratified 1 train, 1 val, 1 test each => 2/2/2
            self.assertEqual(summary["images"], {"train": 2, "val": 2, "test": 2})

            # Verify zero overlap across splits and every species present in every split
            seen: set[str] = set()
            for split in ("train", "val", "test"):
                split_imgs = sorted((out_dir / "images" / split).glob("*.jpg"))
                self.assertEqual(len(split_imgs), 2)
                species_in_split = {extract_species_id(p.name) for p in split_imgs}
                self.assertEqual(species_in_split, {"sp01", "sp02"})

                for img_path in split_imgs:
                    self.assertNotIn(img_path.name, seen)
                    seen.add(img_path.name)

                    lbl_path = out_dir / "labels" / split / f"{img_path.stem}.txt"
                    self.assertTrue(lbl_path.is_file())
                    for line in lbl_path.read_text(encoding="utf-8").splitlines():
                        parts = line.split()
                        self.assertEqual(len(parts), 5)
                        self.assertEqual(parts[0], "0")
                        coords = [float(v) for v in parts[1:]]
                        for c in coords:
                            self.assertGreaterEqual(c, 0.0)
                            self.assertLessEqual(c, 1.0)
                        self.assertGreater(coords[2], 0.0)
                        self.assertGreater(coords[3], 0.0)

            # Verify generated dataset.yaml
            yaml_path = out_dir / "dataset.yaml"
            self.assertTrue(yaml_path.is_file())
            yaml_text = yaml_path.read_text(encoding="utf-8")
            self.assertIn(f"path: {out_dir.resolve().as_posix()}", yaml_text)
            self.assertIn("nc: 1", yaml_text)
            self.assertIn("0: colony", yaml_text)
            self.assertIn("train: images/train", yaml_text)
            self.assertIn("val: images/val", yaml_text)
            self.assertIn("test: images/test", yaml_text)

    def test_prepare_makrai_coco_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw_coco"
            out_dir = tmp_path / "out_coco"
            raw_dir.mkdir(parents=True)

            (raw_dir / "sp01_img01.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (raw_dir / "sp01_img02.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (raw_dir / "sp01_img03.jpg").write_bytes(b"\xff\xd8\xff\xd9")

            coco_payload = {
                "images": [
                    {"id": 1, "file_name": "sp01_img01.jpg", "width": 1000, "height": 1000},
                    {"id": 2, "file_name": "sp01_img02.jpg", "width": 1000, "height": 1000},
                    {"id": 3, "file_name": "sp01_img03.jpg", "width": 1000, "height": 1000},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 17, "bbox": [100, 200, 50, 50]},
                    {"id": 2, "image_id": 1, "category_id": 4, "bbox": [100, 200, 0, 50]},
                    {"id": 3, "image_id": 2, "category_id": 9, "bbox": [400, 400, 80, 60]},
                    {"id": 4, "image_id": 3, "category_id": 22, "bbox": [950, 950, 100, 100]},
                ],
            }
            (raw_dir / "annot_COCO.json").write_text(json.dumps(coco_payload), encoding="utf-8")

            summary = prepare_makrai_dataset(output_root=out_dir, raw_dir=raw_dir, seed=42)
            self.assertEqual(summary["source_format"], "coco")
            self.assertEqual(sum(summary["images"].values()), 3)
            self.assertEqual(sum(summary["boxes"].values()), 3)
            self.assertEqual(summary["dropped_boxes"], 1)
            self.assertTrue((out_dir / "dataset.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
