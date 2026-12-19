"""Dataset preparation pipeline for Makrai et al. (2023) — CC BY 4.0.

Uses only Python standard library so it can be unit-tested locally without
installing heavy computer vision packages. Actual dataset downloads (612 MB)
must only be executed in cloud compute environments (Google Colab / Kaggle).

CLI usage:
    python -m colonyvision.data_prep --output-dir data/makrai_yolo
    python -m colonyvision.data_prep --raw-dir /path/to/raw --output-dir data/makrai_yolo
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Iterable
import urllib.error
import urllib.request
import zipfile

FIGSHARE_ARTICLE_ID = 22022540
FIGSHARE_API_TEMPLATE = "https://api.figshare.com/v2/articles/{article_id}"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IGNORED_TXT_NAMES = {"classes.txt", "notes.txt", "readme.txt", "license.txt"}
SPECIES_PREFIX_RE = re.compile(r"^(sp\d+)(?:[_\-.]|$)", re.IGNORECASE)


def create_yolo_layout(output_root: Path) -> None:
    """Create standard Ultralytics YOLO directory layout."""
    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def extract_species_id(filename: str) -> str:
    """Extract Makrai species code prefix (e.g., 'sp21_img04.jpg' -> 'sp21')."""
    stem = Path(filename).stem
    match = SPECIES_PREFIX_RE.match(stem)
    if match:
        return match.group(1).lower()
    return "unknown"


def normalize_yolo_label_lines(lines: Iterable[str]) -> tuple[list[str], int]:
    """Remap all classes to 0 ('colony'), clamp coords to [0, 1], drop invalid boxes."""
    valid_lines: list[str] = []
    dropped = 0
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            dropped += 1
            continue
        try:
            cx = float(parts[1])
            cy = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            dropped += 1
            continue

        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(w) and math.isfinite(h)):
            dropped += 1
            continue
        if w <= 0.0 or h <= 0.0:
            dropped += 1
            continue

        cx = clamp01(cx)
        cy = clamp01(cy)
        w = clamp01(w)
        h = clamp01(h)
        if w <= 0.0 or h <= 0.0:
            dropped += 1
            continue

        valid_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    return valid_lines, dropped


def coco_bbox_to_yolo(
    bbox: Iterable[float],
    image_width: int,
    image_height: int,
    class_id: int = 0,
) -> str | None:
    """Convert COCO [x_min, y_min, width, height] to YOLO '0 cx cy w h'.

    Returns None when box dimensions are invalid (w <= 0 or h <= 0).
    """
    values = [float(v) for v in bbox]
    if len(values) < 4:
        return None
    x_min, y_min, box_w, box_h = values[:4]
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive integers.")
    if not all(math.isfinite(v) for v in (x_min, y_min, box_w, box_h)):
        return None
    if box_w <= 0.0 or box_h <= 0.0:
        return None

    cx = clamp01((x_min + box_w / 2.0) / image_width)
    cy = clamp01((y_min + box_h / 2.0) / image_height)
    nw = clamp01(box_w / image_width)
    nh = clamp01(box_h / image_height)
    if nw <= 0.0 or nh <= 0.0:
        return None
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def stratified_split(
    items: list[Path],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Deterministically stratify image paths by species prefix into train/val/test."""
    if train_ratio <= 0.0 or val_ratio < 0.0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio must be > 0 and train_ratio + val_ratio < 1.0.")

    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    groups: dict[str, list[Path]] = {}
    for path in sorted(items, key=lambda p: p.name.lower()):
        species = extract_species_id(path.name)
        groups.setdefault(species, []).append(path)

    rng = random.Random(seed)
    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}

    for species in sorted(groups.keys()):
        group = list(groups[species])
        rng.shuffle(group)
        n = len(group)

        if n == 1:
            splits["train"].extend(group)
            continue
        if n == 2:
            splits["train"].append(group[0])
            splits["val"].append(group[1])
            continue

        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0.0 else 0
        n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0.0 else 0
        n_train = n - n_val - n_test

        while n_train < 1:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                n_val -= 1
            n_train = n - n_val - n_test

        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    return splits


def write_dataset_yaml(output_root: Path) -> Path:
    """Write Ultralytics dataset.yaml with absolute path and single class 'colony'."""
    abs_root = output_root.resolve().as_posix()
    yaml_path = output_root / "dataset.yaml"
    content = (
        "# Auto-generated by colonyvision.data_prep (Makrai et al. 2023, CC BY 4.0)\n"
        f"path: {abs_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: colony\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def fetch_figshare_files(
    article_id: int = FIGSHARE_ARTICLE_ID,
    *,
    timeout: int = 30,
    retries: int = 3,
) -> list[dict[str, Any]]:
    """Query Figshare REST API v2 to dynamically discover dataset files."""
    url = FIGSHARE_API_TEMPLATE.format(article_id=article_id)
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ColonyVision-OS/0.1 (CC-BY-4.0 dataset prep)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            files = payload.get("files", [])
            if not isinstance(files, list) or not files:
                raise RuntimeError(f"Figshare article {article_id} returned no files.")
            return files
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))

    raise RuntimeError(f"Failed to query Figshare API ({url}): {last_error}")


def download_file(
    url: str,
    dest_path: Path,
    *,
    expected_size: int | None = None,
    timeout: int = 60,
    retries: int = 3,
    quiet: bool = False,
) -> Path:
    """Download a file with caching, atomic rename, and retry backoff."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file():
        actual_size = dest_path.stat().st_size
        if actual_size > 0 and (expected_size is None or actual_size == expected_size):
            if not quiet:
                print(f"[ColonyVision] Using cached file: {dest_path.name} ({actual_size:,} bytes)")
            return dest_path

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ColonyVision-OS/0.1 (CC-BY-4.0 dataset prep)"},
        )
        try:
            if not quiet:
                print(f"[ColonyVision] Downloading {dest_path.name} (attempt {attempt}/{retries})...")
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_path.replace(dest_path)
            return dest_path
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))

    raise RuntimeError(f"Failed to download {url} -> {dest_path}: {last_error}")


def extract_zip_safe(zip_path: Path, extract_root: Path) -> Path:
    """Extract zip archive skipping macOS metadata; skips if already extracted."""
    target_dir = extract_root / zip_path.stem
    if target_dir.is_dir() and any(target_dir.iterdir()):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member.is_dir() or "__MACOSX" in member_path.parts or member_path.name.startswith("._"):
                continue
            resolved = (target_dir / member_path).resolve()
            if not str(resolved).startswith(str(target_dir.resolve())):
                continue
            resolved.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, resolved.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return target_dir


def _discover_local_sources(raw_dir: Path) -> tuple[list[Path], dict[str, Path], Path | None]:
    """Scan raw_dir for images, YOLO .txt labels, and optional COCO .json fallback."""
    if not raw_dir.exists():
        return [], {}, None

    images: list[Path] = []
    yolo_labels: dict[str, Path] = {}
    coco_candidates: list[Path] = []

    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            images.append(path)
        elif suffix == ".txt" and path.name.lower() not in IGNORED_TXT_NAMES:
            yolo_labels[path.stem] = path
        elif suffix == ".json":
            coco_candidates.append(path)

    coco_json: Path | None = None
    for candidate in sorted(coco_candidates, key=lambda p: ("coco" not in p.name.lower(), p.name.lower())):
        try:
            with candidate.open("r", encoding="utf-8") as fh:
                sample = json.load(fh)
            if isinstance(sample, dict) and "images" in sample and "annotations" in sample:
                coco_json = candidate
                break
        except (OSError, json.JSONDecodeError):
            continue

    return images, yolo_labels, coco_json


def download_makrai_raw(
    raw_dir: Path,
    *,
    article_id: int = FIGSHARE_ARTICLE_ID,
    max_workers: int = 12,
) -> None:
    """Download and extract Makrai dataset files in parallel via Figshare REST API."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_root = raw_dir / "extracted"

    files = fetch_figshare_files(article_id)
    yolo_files: list[dict[str, Any]] = []
    coco_files: list[dict[str, Any]] = []
    image_files: list[dict[str, Any]] = []

    for entry in files:
        name = str(entry.get("name", ""))
        lower = name.lower()
        if "yolo" in lower and lower.endswith(".zip"):
            yolo_files.append(entry)
        elif "coco" in lower and (lower.endswith(".json") or lower.endswith(".zip")):
            coco_files.append(entry)
        elif lower.endswith(".zip") or Path(lower).suffix in IMAGE_EXTENSIONS:
            if "annot" not in lower:
                image_files.append(entry)

    selected = list(image_files)
    if yolo_files:
        selected.extend(yolo_files)
    elif coco_files:
        selected.extend(coco_files)
    else:
        raise RuntimeError(
            f"Could not find YOLO or COCO annotations in Figshare article {article_id}. "
            f"Available files: {[f.get('name') for f in files]}"
        )

    total = len(selected)
    print(f"[ColonyVision] Syncing {total} Makrai files from Figshare ({max_workers} threads)...")

    def _fetch_one(entry: dict[str, Any]) -> Path:
        name = str(entry["name"])
        dl_url = str(entry["download_url"])
        size = int(entry["size"]) if entry.get("size") else None
        dest = raw_dir / name
        if dest.is_file() and dest.stat().st_size > 0 and (size is None or dest.stat().st_size == size):
            return dest
        return download_file(dl_url, dest, expected_size=size, quiet=True)

    downloaded_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, entry) for entry in selected]
        done = 0
        for fut in as_completed(futures):
            downloaded_paths.append(fut.result())
            done += 1
            if done % 50 == 0 or done == total:
                print(f"[ColonyVision] Progress: {done}/{total} files ready")

    for local_path in downloaded_paths:
        if local_path.suffix.lower() == ".zip":
            print(f"[ColonyVision] Extracting {local_path.name}...")
            extract_zip_safe(local_path, extract_root)

    (raw_dir / ".download_complete").write_text("ok\n", encoding="utf-8")


def convert_coco_to_yolo(
    coco_json_path: Path,
    images_dir: Path,
    output_root: Path,
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert COCO JSON annotations into stratified single-class YOLO splits."""
    with coco_json_path.open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    image_lookup: dict[str, Path] = {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "__MACOSX" not in p.parts:
            image_lookup[p.name] = p

    info_by_path: dict[Path, dict[str, Any]] = {}
    for img_info in coco.get("images", []):
        fname = Path(img_info["file_name"]).name
        src_path = image_lookup.get(fname)
        if src_path is not None:
            info_by_path[src_path] = img_info

    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    create_yolo_layout(output_root)
    splits = stratified_split(
        list(info_by_path.keys()),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    image_counts = {"train": 0, "val": 0, "test": 0}
    box_counts = {"train": 0, "val": 0, "test": 0}
    dropped_boxes = 0
    species_set: set[str] = set()

    for split, paths in splits.items():
        for src_image in paths:
            img_info = info_by_path[src_image]
            dst_image = output_root / "images" / split / src_image.name
            shutil.copy2(src_image, dst_image)

            img_w = int(img_info["width"])
            img_h = int(img_info["height"])
            anns = annotations_by_image.get(int(img_info["id"]), [])
            yolo_lines: list[str] = []
            for ann in anns:
                if "bbox" not in ann:
                    continue
                line = coco_bbox_to_yolo(ann["bbox"], img_w, img_h, class_id=0)
                if line is None:
                    dropped_boxes += 1
                else:
                    yolo_lines.append(line)

            label_file = output_root / "labels" / split / f"{dst_image.stem}.txt"
            label_file.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            image_counts[split] += 1
            box_counts[split] += len(yolo_lines)
            species_set.add(extract_species_id(src_image.name))

    yaml_path = write_dataset_yaml(output_root)
    return {
        "source_format": "coco",
        "dataset_yaml": str(yaml_path),
        "images": image_counts,
        "boxes": box_counts,
        "dropped_boxes": dropped_boxes,
        "num_species": len(species_set),
    }


def prepare_makrai_dataset(
    output_root: Path,
    *,
    raw_dir: Path | None = None,
    article_id: int = FIGSHARE_ARTICLE_ID,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end Makrai (CC BY 4.0) preparation: download/cache -> normalize -> stratify -> YAML."""
    resolved_raw = raw_dir if raw_dir is not None else (output_root / "_raw")

    # Extract any pre-existing zip archives in raw_dir first
    if resolved_raw.is_dir():
        for zpath in sorted(resolved_raw.glob("*.zip")):
            extract_zip_safe(zpath, resolved_raw / "extracted")

    images, yolo_labels, coco_json = _discover_local_sources(resolved_raw)

    # Download from Figshare if default cache is not marked complete, or if custom raw_dir is incomplete
    has_yolo = bool(images) and any(img.stem in yolo_labels for img in images)
    has_coco = bool(images) and coco_json is not None
    needs_download = (
        not (has_yolo or has_coco)
        if raw_dir is not None
        else not (resolved_raw / ".download_complete").is_file()
    )
    if needs_download:
        download_makrai_raw(resolved_raw, article_id=article_id)
        images, yolo_labels, coco_json = _discover_local_sources(resolved_raw)
        has_yolo = bool(images) and any(img.stem in yolo_labels for img in images)
        has_coco = bool(images) and coco_json is not None

    if not images:
        raise RuntimeError(f"No images found in {resolved_raw}.")

    if has_yolo:
        matched_images = [img for img in images if img.stem in yolo_labels]
        create_yolo_layout(output_root)
        splits = stratified_split(
            matched_images,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

        image_counts = {"train": 0, "val": 0, "test": 0}
        box_counts = {"train": 0, "val": 0, "test": 0}
        dropped_boxes = 0
        species_set: set[str] = set()

        for split, paths in splits.items():
            for src_image in paths:
                dst_image = output_root / "images" / split / src_image.name
                shutil.copy2(src_image, dst_image)

                raw_lines = yolo_labels[src_image.stem].read_text(encoding="utf-8").splitlines()
                clean_lines, dropped = normalize_yolo_label_lines(raw_lines)
                dropped_boxes += dropped

                label_file = output_root / "labels" / split / f"{dst_image.stem}.txt"
                label_file.write_text(
                    "\n".join(clean_lines) + ("\n" if clean_lines else ""),
                    encoding="utf-8",
                )
                image_counts[split] += 1
                box_counts[split] += len(clean_lines)
                species_set.add(extract_species_id(src_image.name))

        yaml_path = write_dataset_yaml(output_root)
        return {
            "source_format": "yolo",
            "dataset_yaml": str(yaml_path),
            "images": image_counts,
            "boxes": box_counts,
            "dropped_boxes": dropped_boxes,
            "num_species": len(species_set),
        }

    if has_coco and coco_json is not None:
        return convert_coco_to_yolo(
            coco_json_path=coco_json,
            images_dir=resolved_raw,
            output_root=output_root,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )

    raise RuntimeError(
        f"Found {len(images)} images in {resolved_raw}, but no matching YOLO .txt labels or COCO JSON."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m colonyvision.data_prep",
        description="Prepare Makrai et al. (2023) CC BY 4.0 dataset into single-class YOLO format.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output YOLO dataset root directory (creates images/, labels/, dataset.yaml).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional directory with cached/raw Makrai files (defaults to <output-dir>/_raw).",
    )
    parser.add_argument("--article-id", type=int, default=FIGSHARE_ARTICLE_ID)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = prepare_makrai_dataset(
        output_root=args.output_dir,
        raw_dir=args.raw_dir,
        article_id=args.article_id,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    total_images = sum(summary["images"].values())
    total_boxes = sum(summary["boxes"].values())
    print(f"[ColonyVision] Prepared Makrai YOLO dataset ({summary['source_format'].upper()}) -> {args.output_dir}")
    print(f"[ColonyVision] dataset.yaml : {summary['dataset_yaml']}")
    print(f"[ColonyVision] Species      : {summary['num_species']}")
    print(
        f"[ColonyVision] Images ({total_images}) : "
        f"train={summary['images']['train']}, val={summary['images']['val']}, test={summary['images']['test']}"
    )
    print(
        f"[ColonyVision] Boxes  ({total_boxes}) : "
        f"train={summary['boxes']['train']}, val={summary['boxes']['val']}, test={summary['boxes']['test']} "
        f"(dropped invalid={summary['dropped_boxes']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
