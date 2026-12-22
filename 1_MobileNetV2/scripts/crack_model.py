"""Model loading and prediction helpers used by predict.py."""
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = 224
CLASSES = ["Cracked", "Not Cracked"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "crack_mobilenetv2.keras"


def load_model(path=MODEL_PATH):
    import keras  # imported lazily so the app starts fast
    return keras.models.load_model(path)


def _prep(images):
    arr = [np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
           for im in images]
    return np.stack(arr)  # 0..255; the model rescales internally


def predict_image(model, image):
    """Return (crack_probability, label) for one PIL image."""
    p = float(model.predict(_prep([image]), verbose=0)[0][0])
    return p, CLASSES[0] if p >= 0.5 else CLASSES[1]


def scan_tiles(model, image, tile=256, stride=None, batch=32):
    """Slide a window over a large image (e.g. a BLK360 panorama).

    Returns a 2-D array of crack probabilities, one per tile, plus the tile boxes.
    """
    stride = stride or tile
    image = image.convert("RGB")
    w, h = image.size
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    ys = list(range(0, max(h - tile, 0) + 1, stride))
    if xs[-1] + tile < w:  # last tiles sit flush with the right and bottom edges
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    boxes = [(x, y, min(x + tile, w), min(y + tile, h)) for y in ys for x in xs]
    probs = []
    for i in range(0, len(boxes), batch):
        crops = [image.crop(b) for b in boxes[i:i + batch]]
        probs.extend(model.predict(_prep(crops), verbose=0)[:, 0].tolist())
    return np.array(probs).reshape(len(ys), len(xs)), boxes
