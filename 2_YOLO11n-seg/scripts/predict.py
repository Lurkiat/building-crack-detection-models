"""Find, mark and measure cracks in images.

  python scripts/predict.py                            images in put_images_here/, or asks for a path
  python scripts/predict.py photo.jpg my_folder        your own images or folders
  python scripts/predict.py photo.jpg --tile 640       large image: check it in 640 px tiles
  python scripts/predict.py my_folder --tile auto      use tiles only for images longer than 1100 px
  python scripts/predict.py photo.jpg --mm-per-px 0.25 give sizes in millimetres

Results are saved in results/: results.csv (summary and one line per image), measurements.csv (one line
per numbered box) and one marked image per input.
start_here.bat runs this script with --tile auto --open.
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crack_yolo import YOLO, cv2, measure_crack  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INBOX = ROOT / "put_images_here"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUTO_TILE, AUTO_SIDE = 640, 1100
LIKELY, POSSIBLE, NO_CRACK, UNREAD = "Likely crack", "Possible crack", "No crack found", "Could not open"
SURE = 0.5                # confidence that counts as a likely crack
MEASUREMENTS = ["Image", "Box number", "Confidence", "Length", "Average width", "Maximum width", "Unit",
                "Width class", "Box left (px)", "Box top (px)", "Box width (px)", "Box height (px)"]


def collect(inputs):
    files = []
    for item in map(Path, inputs):
        if item.is_dir():
            found = sorted(p for p in item.rglob("*") if p.is_file())
            images = [p for p in found if p.suffix.lower() in EXTS]
            if len(found) > len(images):
                print(f"skipped {len(found) - len(images)} file(s) that are not JPG, PNG or BMP in {item.name}")
            files += images
        elif not item.is_file():
            print(f"{item}: not found, skipped")
        elif item.suffix.lower() in EXTS:
            files.append(item)
        else:
            print(f"{item.name}: only JPG, PNG and BMP images can be used, skipped")
    if not files:
        sys.exit("no images found")
    return files


def choose_inputs():
    """Use the images in put_images_here, or ask for a path when it has none."""
    if INBOX.is_dir() and any(p.suffix.lower() in EXTS for p in INBOX.rglob("*")):
        print(f"Checking the images in {INBOX.name}.")
        return [INBOX]
    print(f"There are no JPG, PNG or BMP images in the folder {INBOX.name}.\n"
          "Put images there and start again, or paste the path of an image or a folder here.\n"
          "A folder can hold any number of images. Nothing is copied or changed.")
    while True:
        try:
            line = input("\nPath (or only Enter to close): ").strip()
        except EOFError:
            line = ""
        if not line:
            sys.exit(3)  # start_here.bat closes without an error message
        paths = [Path(p) for p in re.findall(r'"([^"]+)"', line) or [line]]
        missing = [p for p in paths if not p.exists()]
        if not missing:
            return paths
        print(f"Not found: {missing[0]}")


def starts(size, tile, step):
    """Tile start positions that cover the whole side, the last one flush with the edge."""
    last = max(size - tile, 0)
    return sorted({*range(0, last, step), last})


def find_whole(model, img, conf, device):
    """Run the model once on the whole image. Yields (mask, confidence) for each crack."""
    r = model.predict(img, conf=conf, retina_masks=True, device=device, verbose=False)[0]
    if r.masks is not None:
        yield from zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.tolist())


def find_tiled(model, img, tile, conf, device, min_pixels=30):
    """Run the model on overlapping tiles, join touching areas. Yields (mask, confidence)."""
    h, w = img.shape[:2]
    mask, best = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float32)
    step = max(int(tile * 0.8), 1)
    for y in starts(h, tile, step):
        for x in starts(w, tile, step):
            for m, c in find_whole(model, img[y:y + tile, x:x + tile], conf, device):
                mask[y:y + tile, x:x + tile][m] = 1
                area = best[y:y + tile, x:x + tile]
                area[m] = np.maximum(area[m], c)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for j in range(1, n):
        if stats[j][4] >= min_pixels:
            part = labels == j
            yield part, float(best[part].max())


def process(model, path, img, out_path, a, counter):
    """Mark and measure the cracks of one image. Returns one row per crack."""
    side = max(img.shape[:2])
    tile = (AUTO_TILE if side > AUTO_SIDE else 0) if a.tile == "auto" else int(a.tile or 0)
    found = find_tiled(model, img, tile, a.conf, a.device) if tile else find_whole(model, img, a.conf, a.device)
    marked, every, rows, labels = img.copy(), np.zeros(img.shape[:2], bool), [], []
    for mask, c in found:
        size = measure_crack(mask, a.mm_per_px)
        if size is None:
            continue
        ys, xs = np.nonzero(mask)
        x, y, w, h = int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        every |= mask
        labels.append((x, y, w, h))
        rows.append({"crack": len(rows) + 1, "confidence": c, "box": (x, y, w, h), **size})
    marked[every] = (0.35 * marked[every] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
    thick, scale = max(1, round(side / 800)), max(0.5, side / 1800)
    for number, (x, y, w, h) in enumerate(labels, 1):
        cv2.rectangle(marked, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), thick)
        cv2.putText(marked, str(number), (x + 4, max(y - 6, int(28 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), thick + 1)
    cv2.imwrite(str(out_path), marked)
    print(f"{counter} {path.name}: "
          + (f"{len(rows)} found, {every.mean():.2%} of the image" if rows else "no crack found"), flush=True)
    for r in rows:
        print(f"   {r['crack']}: confidence {r['confidence']:.2f}, length {r['length']} {r['unit']}, "
              f"max width {r['max_width']} {r['unit']}")
    return rows


def save_table(path, rows, total, unit):
    """Write the summary and one line per image, most suspicious first. False if the file is locked."""
    results = [row[1] for row in rows]
    lines = [
        ["SUMMARY"],
        ["Images checked", f"{len(rows)} of {total}"],
        [LIKELY, results.count(LIKELY), f"Confidence {SURE:.0%} or more. Look at these first."],
        [POSSIBLE, results.count(POSSIBLE), f"Confidence below {SURE:.0%}. Not sure, check by eye."],
        [NO_CRACK, results.count(NO_CRACK), "Nothing is marked in red. A crack can still be missed."],
        [UNREAD, results.count(UNREAD), "The file is damaged or is not an image."],
        ["Note", "The marks can be wrong, for example on window frames, railings and branches. Always check by eye."],
        ["Sizes", "In millimetres, from the --mm-per-px value." if unit == "mm" else
         "In pixels (px), not millimetres. The size of every numbered box is in measurements.csv."],
        [],
        ["Result", "Highest confidence", "Image", "Result image", "What it means"],
    ]
    for c, result, image, meaning, marked in sorted(rows, key=lambda row: -row[0]):
        lines.append([result, f"{c:.0%}" if c > 0 else "", image, marked, meaning])
    try:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(lines)
    except PermissionError:  # open in Excel
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Crack segmentation (YOLO11n-seg)")
    ap.add_argument("inputs", nargs="*", help="images or folders (default: put_images_here)")
    ap.add_argument("--weights", default=str(ROOT / "models" / "crack_yolo11n_seg.pt"))
    ap.add_argument("--conf", type=float, default=0.25, help="lowest confidence that is reported")
    ap.add_argument("--tile", metavar="PIXELS", help="check large images tile by tile: a tile size, or auto")
    ap.add_argument("--mm-per-px", type=float, help="real size of one pixel in millimetres")
    ap.add_argument("--device", help="cpu, or 0 for the first GPU")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--open", action="store_true",
                    help="save in a new dated folder inside --out and open it (Windows)")
    a = ap.parse_args()
    if a.tile and a.tile != "auto" and not (a.tile.isdigit() and int(a.tile) >= 64):
        ap.error("--tile must be a number of pixels (64 or more), or auto")
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    files = collect(a.inputs or choose_inputs())
    out = Path(a.out)
    if a.open:
        out = out / time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} image(s). Loading the model ...", flush=True)
    model = YOLO(a.weights)

    unit = "mm" if a.mm_per_px else "px"
    digits = max(3, len(str(len(files))))
    rows = []
    # Both tables are written image by image, so a stopped run keeps the finished images.
    with open(out / "measurements.csv", "w", newline="", encoding="utf-8-sig") as f:
        measurements = csv.writer(f)
        measurements.writerow(MEASUREMENTS)
        for number, path in enumerate(files, 1):
            counter = f"[{number}/{len(files)}]"
            img = cv2.imread(str(path))
            if img is None:
                print(f"{counter} {path.name}: could not be read", flush=True)
                rows.append((-1.0, UNREAD, path.name, "The file could not be opened.", ""))
            else:
                name = f"{number:0{digits}d}_{path.stem}_result.jpg"
                cracks = process(model, path, img, out / name, a, counter)
                for r in cracks:
                    measurements.writerow([path.name, r["crack"], f"{r['confidence']:.0%}", r["length"], r["avg_width"],
                                           r["max_width"], unit, r["severity"] if a.mm_per_px else "", *r["box"]])
                f.flush()
                best = max((r["confidence"] for r in cracks), default=0.0)
                if cracks:
                    result = LIKELY if best >= SURE else POSSIBLE
                    meaning = (f"{len(cracks)} place{'s' * (len(cracks) > 1)} marked in red. "
                               f"Longest: {max(r['length'] for r in cracks):g} {unit}. "
                               f"Widest: {max(r['max_width'] for r in cracks):g} {unit}.")
                else:
                    result, meaning = NO_CRACK, "Nothing is marked."
                rows.append((best, result, path.name, meaning, name))
            save_table(out / "results.csv", rows, len(files), unit)

    if not save_table(out / "results.csv", rows, len(files), unit):
        save_table(out / "results_final.csv", rows, len(files), unit)
        print("results.csv is open in another program, so the full table is in results_final.csv")
    results = [row[1] for row in rows]
    cracked, unread = results.count(LIKELY) + results.count(POSSIBLE), results.count(UNREAD)
    print(f"\n{cracked} of {len(files)} image(s) with a possible crack"
          + (f", {unread} could not be read" if unread else ""))
    print(f"Saved results to {out.resolve()}")
    if a.open and hasattr(os, "startfile"):
        os.startfile(out.resolve())


if __name__ == "__main__":
    main()
