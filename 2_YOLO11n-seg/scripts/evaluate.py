"""Measure the model on labelled images (no training).

  python scripts/evaluate.py --data my_data/data.yaml             your own data
  python scripts/evaluate.py                                      crack-seg test set (downloads about 92 MB)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths

ROOT = Path(__file__).resolve().parent.parent


def pixel_iou(model, images, conf, device):
    """Overlap of predicted and labelled crack pixels: all images together, and the mean per image."""
    inter = union = missed = 0
    per_image = []
    for path, label in zip(images, img2label_paths([str(p) for p in images])):
        r = model.predict(str(path), conf=conf, retina_masks=True, device=device, verbose=False)[0]
        h, w = r.orig_img.shape[:2]
        truth = np.zeros((h, w), np.uint8)
        lines = Path(label).read_text().splitlines() if Path(label).exists() else []
        for line in lines:
            points = np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]
            cv2.fillPoly(truth, [points.round().astype(np.int32)], 1)
        found = np.zeros((h, w), bool) if r.masks is None else (r.masks.data.cpu().numpy() > 0.5).any(0)
        i, u = int((found & (truth > 0)).sum()), int((found | (truth > 0)).sum())
        inter, union = inter + i, union + u
        per_image.append(i / u if u else 1.0)
        missed += bool(truth.any() and not found.any())
    return {"pixel_iou": round(inter / max(union, 1), 4), "mean_image_iou": round(float(np.mean(per_image)), 4),
            "crack_images_with_no_detection": missed}


def evaluate(weights, data, split="test", conf=0.25, device=None):
    model = YOLO(weights)
    r = model.val(data=data, split=split, device=device, plots=False, workers=0,
                  project=str(ROOT / "runs"), name="evaluate").results_dict
    folder = Path(check_det_dataset(data)[split])
    images = sorted(p for p in folder.rglob("*") if p.suffix[1:].lower() in IMG_FORMATS)
    out = {"split": split, "images": len(images)}
    for name, key in (("box", "B"), ("mask", "M")):
        out[name] = {k: round(float(r[f"metrics/{m}({key})"]), 4) for k, m in
                     (("precision", "precision"), ("recall", "recall"), ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"))}
    out.update(pixel_iou(YOLO(weights), images, conf, device))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="crack-seg.yaml", help="data.yaml of a YOLO segmentation dataset")
    ap.add_argument("--weights", default=str(ROOT / "models" / "crack_yolo11n_seg.pt"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--conf", type=float, default=0.25, help="confidence used for IoU")
    ap.add_argument("--device", help="cpu, or 0 for the first GPU")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.weights, a.data, a.split, a.conf, a.device), indent=2))


if __name__ == "__main__":
    main()
