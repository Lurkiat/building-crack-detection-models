"""Tell building surfaces from other things in a large image (people, trees, sky, menus ...).

Uses SegFormer-B0 trained on ADE20K (150 classes, models/scene_objects/) through ONNX Runtime.
Only classes listed in GROUPS count as "other objects"; every other class is treated as a surface.

SegFormer misreads close-ups of concrete (often as sky or trees), so objects are separated only when the
image is clearly a view of a building with its surroundings (see _is_scene). In a close-up, every possible
crack stays marked as a crack.
"""
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "scene_objects" / "segformer_b0_ade20k.onnx"
WINDOW = 512
OVERLAP = 128
SHORT_SIDE = 1024          # large images are reduced to this height or width first
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

MIN_SHARE = 0.3            # share of a tile that other objects must cover
SCENE_BUILDING = 0.05      # a scene has at least this share of confident building or wall pixels,
SCENE_OBJECTS = 0.05       # this share of confident object pixels,
SCENE_CLASSES = 5          # and this many classes that each cover more than 2% of the image
FLAT_SHARE = 0.35          # share of a tile with one identical colour: menu or empty background

# ADE20K class numbers (0-based)
GROUPS = {
    "person": [12, 92],
    "plant": [4, 9, 17, 66, 72],
    "sky": [2],
    "vehicle": [20, 76, 80, 83, 90, 102, 103, 116, 127],
    "pole, sign or menu": [43, 87, 93, 100, 136, 149],
    "railing or fence": [32, 38, 95],
    "window or door": [8, 14, 18, 58, 63],
    "screen": [74, 130, 141, 143],
}
GROUND = [3, 6, 11, 13, 29, 46, 52, 54, 91, 94]
BUILDING = [0, 1, 25, 48]


class SceneObjects:
    def __init__(self, path=MODEL_PATH):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def label_map(self, image):
        """Return class numbers and their probabilities at a quarter of the working resolution."""
        scale = min(1, SHORT_SIDE / min(image.size))
        w, h = (max(WINDOW, round(v * scale)) for v in image.size)
        pixels = np.asarray(image.resize((w, h), Image.BILINEAR))
        total = np.zeros((150, h // 4 + 1, w // 4 + 1), np.float32)
        count = np.zeros(total.shape[1:], np.float32)
        for y in _starts(h):
            for x in _starts(w):
                crop = (pixels[y:y + WINDOW, x:x + WINDOW].astype(np.float32) - MEAN) / STD
                logits = self.session.run(None, {self.input_name: crop.transpose(2, 0, 1)[None]})[0][0]
                prob = np.exp(logits - logits.max(0))
                area = np.s_[y // 4:y // 4 + WINDOW // 4, x // 4:x // 4 + WINDOW // 4]
                total[(slice(None), *area)] += prob / prob.sum(0)
                count[area] += 1
        total = total[:, :h // 4, :w // 4] / np.maximum(count[:h // 4, :w // 4], 1)
        return total.argmax(0), total.max(0)

    def tile_objects(self, image, boxes):
        """Return, for each box, the name of the object it lies on, or "" for a surface."""
        labels, confidence = self.label_map(image)
        groups = {**GROUPS, "ground": GROUND} if _is_scene(labels, confidence) else {}
        pixels = np.asarray(image)
        fx, fy = labels.shape[1] / image.width, labels.shape[0] / image.height
        names = []
        for x0, y0, x1, y1 in boxes:
            if _flat_share(pixels[y0:y1, x0:x1]) >= FLAT_SHARE:
                names.append("menu or empty")
                continue
            part = labels[int(y0 * fy):max(int(y1 * fy), int(y0 * fy) + 1),
                          int(x0 * fx):max(int(x1 * fx), int(x0 * fx) + 1)]
            shares = {name: np.isin(part, ids).mean() for name, ids in groups.items()}
            found = sum(shares.values()) >= MIN_SHARE
            names.append(max(shares, key=shares.get) if found else "")
        return names


def _is_scene(labels, confidence):
    objects = np.isin(labels, sum(GROUPS.values(), []))
    building = np.isin(labels, BUILDING)
    share = np.bincount(labels.ravel(), minlength=150) / labels.size
    return (
        (building & (confidence > 0.7)).mean() >= SCENE_BUILDING
        and (objects & (confidence > 0.8)).mean() >= SCENE_OBJECTS
        and (share > 0.02).sum() >= SCENE_CLASSES
    )


def _starts(size):
    count = int(np.ceil((size - WINDOW) / (WINDOW - OVERLAP))) + 1
    return [round(i * (size - WINDOW) / max(count - 1, 1)) // 4 * 4 for i in range(count)]


def _flat_share(tile):
    """Share of the tile taken by its most common exact colour."""
    rgb = tile.reshape(-1, 3).astype(np.uint32)
    codes = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    return np.unique(codes, return_counts=True)[1].max() / codes.size
