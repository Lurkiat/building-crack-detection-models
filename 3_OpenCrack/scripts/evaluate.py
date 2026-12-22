"""Measure the model on labelled images (no training).

  python scripts/evaluate.py --data my_data/data.yaml             your own data
  python scripts/evaluate.py --data my_data/data.yaml --fine      more overlap between tiles (twice as slow)

The data has the YOLO segmentation layout, so one labelled set works for YOLO11n-seg and OpenCrack.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from opencrack_model import OpenCrack

ROOT = Path(__file__).resolve().parent.parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(data, split):
    """Images of one split. Paths in data.yaml are relative to its own folder."""
    data = Path(data).resolve()
    entry = yaml.safe_load(data.read_text(encoding="utf-8")).get(split)
    if not isinstance(entry, str):
        raise SystemExit(f"{data.name} needs one folder for '{split}', for example: {split}: images/{split}")
    images = sorted(p for p in (data.parent / entry).rglob("*") if p.suffix.lower() in EXTS)
    if not images:
        raise SystemExit(f"no images found in {data.parent / entry}")
    return images


def label_path(image):
    """images/test/a.jpg has its labels in labels/test/a.txt."""
    parts = list(image.with_suffix(".txt").parts)
    at = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:at], "labels", *parts[at + 1:])


def read_mask(image, h, w):
    """Labelled crack pixels (0 or 1), drawn from the polygons in the label file."""
    truth, label = np.zeros((h, w), np.uint8), label_path(image)
    for line in label.read_text().splitlines() if label.exists() else []:
        points = np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]
        cv2.fillPoly(truth, [points.round().astype(np.int32)], 1)
    return truth


def evaluate(weights, data, split="test", fine=False):
    model = OpenCrack(weights)
    hit = found_px = truth_px = missed = false_alarm = cracked = 0
    per_image = []
    images = list_images(data, split)
    for number, path in enumerate(images, 1):
        img = cv2.imread(str(path))
        truth = read_mask(path, *img.shape[:2]) > 0
        found = model.probability(img, fine) > 0.5
        i, u = int((found & truth).sum()), int((found | truth).sum())
        hit, found_px, truth_px = hit + i, found_px + int(found.sum()), truth_px + int(truth.sum())
        per_image.append(i / u if u else 1.0)
        cracked += bool(truth.any())
        missed += bool(truth.any() and not found.any())
        false_alarm += bool(found.any() and not truth.any())
        print(f"\r{number}/{len(images)}", end="", flush=True)
    print()
    return {"split": split, "images": len(images), "fine": fine,
            "pixel_iou": round(hit / max(found_px + truth_px - hit, 1), 4),
            "pixel_precision": round(hit / max(found_px, 1), 4),
            "pixel_recall": round(hit / max(truth_px, 1), 4),
            "mean_image_iou": round(float(np.mean(per_image)), 4),
            "crack_images": cracked, "crack_images_with_no_detection": missed,
            "crack_free_images_with_a_mark": false_alarm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml of a YOLO segmentation dataset")
    ap.add_argument("--weights", default=str(ROOT / "models" / "opencrack_nnunet.onnx"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--fine", action="store_true", help="more overlap between tiles, as in nnU-Net (twice as slow)")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.weights, a.data, a.split, a.fine), indent=2))


if __name__ == "__main__":
    main()
