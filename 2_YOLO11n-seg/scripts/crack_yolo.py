"""
crack_yolo.py - Train and run a YOLO crack-segmentation model, then measure each crack.

Install:
    pip install ultralytics opencv-python

Usage:
    # 1) Train (downloads the public crack-seg dataset automatically; a GPU is strongly recommended)
    python crack_yolo.py train --epochs 50

    # 2) Detect cracks in a photo or a folder of photos
    python crack_yolo.py predict --weights runs/segment/train/weights/best.pt --source my_photos/

    # Optional: give the real-world scale to get millimetres instead of pixels
    python crack_yolo.py predict --weights best.pt --source wall.jpg --mm-per-px 0.25

Output (in ./crack_results/):
    <image>_cracks.jpg   - photo with cracks highlighted
    report.csv           - one row per crack: confidence, length, average width, max width, severity
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def skeletonize(mask):
    """Zhang-Suen thinning (numpy only, no scikit-image needed). Returns a bool skeleton."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = img
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(np.int32) for n in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(np.int32) for i in range(8))
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (P[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if remove.any():
                img[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


# ---------------------------------------------------------------- training
def train_model(data="crack-seg.yaml", base_model="yolo11n-seg.pt",
                epochs=50, imgsz=640, batch=16, device=None):
    """Train a segmentation model. Returns the path to the best weights."""
    model = YOLO(base_model)
    results = model.train(data=data, epochs=epochs, imgsz=imgsz,
                          batch=batch, device=device)
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining finished. Best weights: {best}")
    return best


# ---------------------------------------------------------------- measuring
def measure_crack(mask, mm_per_px=None):
    """Measure one binary crack mask (H x W, values 0/1).

    Length = number of pixels in the mask's 1-pixel-wide skeleton.
    Width  = (distance to the crack edge x 2) - 1, sampled along the skeleton.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool)  # crop for speed
    skeleton = skeletonize(mask)
    length_px = int(skeleton.sum())
    if length_px == 0:
        return None

    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    widths = np.maximum(dist[skeleton] * 2 - 1, 1)  # -1: centre pixel counted once
    avg_w, max_w = float(widths.mean()), float(widths.max())

    scale = mm_per_px if mm_per_px else 1.0
    unit = "mm" if mm_per_px else "px"
    return {
        "length": round(length_px * scale, 1),
        "avg_width": round(avg_w * scale, 2),
        "max_width": round(max_w * scale, 2),
        "unit": unit,
        "severity": severity(max_w * scale) if mm_per_px else "set --mm-per-px",
    }


def severity(max_width_mm):
    """Rough width-based categories. Adjust to your local code or inspection standard."""
    if max_width_mm < 0.3:
        return "hairline"
    if max_width_mm < 1.0:
        return "fine"
    if max_width_mm < 2.0:
        return "medium"
    return "wide - inspect"


# ---------------------------------------------------------------- prediction
def detect_cracks(weights, source, out_dir="crack_results", conf=0.25,
                  mm_per_px=None, device=None):
    """Run the model on an image, folder, or video and write images + a CSV report."""
    model = YOLO(weights)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for r in model.predict(source=source, conf=conf, device=device, stream=True,
                           retina_masks=True, verbose=False):
        name = Path(r.path).stem
        cv2.imwrite(str(out / f"{name}_cracks.jpg"), r.plot(boxes=False))

        if r.masks is None:
            rows.append({"image": name, "crack": 0, "confidence": "", "length": "",
                         "avg_width": "", "max_width": "", "unit": "", "severity": "no crack found"})
            print(f"{name}: no crack found")
            continue

        # Measure the pixel masks. The polygons in r.masks.xy join separate pieces with a line,
        # which made some cracks look much longer than they are.
        masks = r.masks.data.cpu().numpy() > 0.5
        for i, (mask, c) in enumerate(zip(masks, r.boxes.conf.tolist()), start=1):
            m = measure_crack(mask, mm_per_px)
            if m is None:
                continue
            rows.append({"image": name, "crack": i, "confidence": round(c, 3), **m})
            print(f"{name} crack {i}: conf {c:.2f}, length {m['length']} {m['unit']}, "
                  f"max width {m['max_width']} {m['unit']}, {m['severity']}")

    with open(out / "report.csv", "w", newline="", encoding="utf-8-sig") as f:
        fields = ["image", "crack", "confidence", "length", "avg_width", "max_width", "unit", "severity"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to {out.resolve()}")
    return rows


# ---------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(description="YOLO crack segmentation")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a model")
    t.add_argument("--data", default="crack-seg.yaml", help="dataset yaml (default: public crack-seg)")
    t.add_argument("--model", default="yolo11n-seg.pt", help="base model: n/s/m/l/x sizes")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")

    d = sub.add_parser("predict", help="find and measure cracks")
    d.add_argument("--weights", required=True, help="trained .pt file")
    d.add_argument("--source", required=True, help="image, folder, or video")
    d.add_argument("--out", default="crack_results")
    d.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    d.add_argument("--mm-per-px", type=float, default=None, help="real-world scale, e.g. 0.25")
    d.add_argument("--device", default=None)

    a = p.parse_args()
    if a.cmd == "train":
        train_model(a.data, a.model, a.epochs, a.imgsz, a.batch, a.device)
    else:
        detect_cracks(a.weights, a.source, a.out, a.conf, a.mm_per_px, a.device)


if __name__ == "__main__":
    main()
