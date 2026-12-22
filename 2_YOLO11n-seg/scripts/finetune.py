"""Continue training the crack model.

  python scripts/finetune.py --data my_data/data.yaml --epochs 50       your own data
  python scripts/finetune.py --data crack-seg.yaml --epochs 50          more epochs on crack-seg (downloads 92 MB)

A GPU is strongly recommended (--device 0). The original model file is not changed.
"""
import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml of a YOLO segmentation dataset")
    ap.add_argument("--weights", default=str(ROOT / "models" / "crack_yolo11n_seg.pt"), help="starting model")
    ap.add_argument("--out", default=str(ROOT / "models" / "crack_yolo11n_seg_ft.pt"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="lower this if memory runs out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", help="cpu, or 0 for the first GPU")
    a = ap.parse_args()

    out = Path(a.out)
    if out.resolve() == Path(a.weights).resolve():
        sys.exit("--out must be a different file from --weights")
    result = YOLO(a.weights).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                                   device=a.device, project=str(ROOT / "runs"), name="finetune")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(result.save_dir) / "weights" / "best.pt", out)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
