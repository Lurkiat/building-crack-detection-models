"""OpenCrack nnU-Net in ONNX format: run it on an image and measure the cracks it finds.

The steps follow nnU-Net: normalise each colour channel over the whole image, run overlapping
256 px tiles, blend them with a Gaussian weight and mark a pixel when crack is more likely than not.
"""
import sys

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError as error:
    if sys.platform != "win32":
        raise
    sys.exit(f"{error}\n\nWindows is probably missing the Microsoft Visual C++ runtime. Install it from\n"
             "https://aka.ms/vs/17/release/vc_redist.x64.exe and start again.")

TILE, BATCH = 256, 4
STEP, FINE_STEP = 192, 128  # distance between tiles; nnU-Net itself uses 128, which takes about twice as long


def gaussian(size=TILE):
    """Weight of each tile pixel: high in the middle, low at the edges (as in nnU-Net)."""
    line = np.exp(-0.5 * ((np.arange(size) - size // 2) / (size / 8)) ** 2)
    weight = np.outer(line, line).astype(np.float32)
    return np.maximum(weight, weight[weight > 0].min())


def starts(size, step):
    """Evenly spaced tile positions that cover the whole side."""
    count = int(np.ceil((size - TILE) / step)) + 1
    return [int(round(i * (size - TILE) / max(count - 1, 1))) for i in range(count)]


class OpenCrack:
    def __init__(self, path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.weight = gaussian()

    def probability(self, bgr, fine=False, progress=None):
        """Crack probability (0 to 1) of every pixel. fine=True overlaps the tiles by half, as nnU-Net does."""
        h, w = bgr.shape[:2]
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mean, std = (v.ravel().astype(np.float32) for v in cv2.meanStdDev(image))
        std = np.maximum(std, 1e-8)
        # Small images get a neutral border up to the tile size.
        ph, pw = max(TILE - h, 0), max(TILE - w, 0)
        top, left = ph // 2, pw // 2
        fill = tuple(float(v) for v in mean)
        if ph or pw:
            image = cv2.copyMakeBorder(image.astype(np.float32), top, ph - top, left, pw - left,
                                       cv2.BORDER_CONSTANT, value=fill)
        H, W = image.shape[:2]
        total, norm = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        step = FINE_STEP if fine else STEP
        places = [(y, x) for y in starts(H, step) for x in starts(W, step)]
        for i in range(0, len(places), BATCH):
            part = places[i:i + BATCH]
            tiles = np.stack([image[y:y + TILE, x:x + TILE] for y, x in part]).astype(np.float32)
            tiles = ((tiles - mean) / std).transpose(0, 3, 1, 2)
            logits = self.session.run(None, {"image": np.ascontiguousarray(tiles)})[0]
            for (y, x), one in zip(part, logits):
                total[y:y + TILE, x:x + TILE] += one * self.weight
                norm[y:y + TILE, x:x + TILE] += self.weight
            if progress:
                progress(min(i + BATCH, len(places)), len(places))
        logit = (total / norm)[top:top + h, left:left + w]
        return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))


def split_cracks(probability, min_pixels):
    """Separate the marked pixels into connected cracks. Yields (box, mask inside the box, confidence).

    Confidence is the average crack probability of the marked pixels, so it lies between 0.5 and 1.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((probability > 0.5).astype(np.uint8), connectivity=8)
    for j in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[j])
        if area >= min_pixels:
            mask = labels[y:y + h, x:x + w] == j
            yield (x, y, w, h), mask, float(probability[y:y + h, x:x + w][mask].mean())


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
