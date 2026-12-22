"""Measure the model on your own labelled images (no training).

Data layout:
  DATA_DIR/cracked/*.jpg
  DATA_DIR/not_cracked/*.jpg

  python scripts/evaluate.py --data DATA_DIR
"""
import argparse
import json
import pathlib
import sys

from tensorflow import keras

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from train import evaluate, image_ds, list_images  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "crack_mobilenetv2.keras"))
    a = ap.parse_args()

    paths, labels = list_images(pathlib.Path(a.data))
    if len(paths) == 0:
        sys.exit("no images found in cracked/ and not_cracked/")
    model = keras.models.load_model(a.model)
    prob = model.predict(image_ds(paths, labels, False), verbose=0)
    print(json.dumps(evaluate(prob, labels), indent=2))


if __name__ == "__main__":
    main()
