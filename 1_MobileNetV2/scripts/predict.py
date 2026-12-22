"""Run the crack classifier on images.

  python scripts/predict.py                          images in put_images_here/, or asks for a path
  python scripts/predict.py photo.jpg my_folder      your own images or folders
  python scripts/predict.py photo.jpg --scan 256     large image: check 256 px tiles, mark the hits
  python scripts/predict.py photo.jpg --auto         scan large images, classify small ones as a whole

Results are printed and saved in results/: results.csv and one marked image per input.
In scanned images, red tiles are at least 90% likely to be cracked; orange tiles are less certain.
Blue tiles looked like cracks but lie on another object (person, plant, sky, menu ...) and are not counted.
start_here.bat runs this script with --auto --open.
"""
import argparse
import csv
import datetime
import os
import pathlib
import re
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError  # noqa: E402

import crack_model  # noqa: E402
import scene_objects  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
INBOX = ROOT / "put_images_here"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUTO_TILE = 256           # the model was trained on patches of about this size
AUTO_SCAN_FROM = 512      # --auto scans images whose shorter side is at least this long
SURE = 0.9
RED, ORANGE, GREEN, BLUE = (215, 25, 28), (255, 150, 0), (26, 130, 60), (0, 110, 230)
Image.MAX_IMAGE_PIXELS = None
LIKELY, POSSIBLE, NO_CRACK, UNREAD = "Likely crack", "Possible crack", "No crack found", "Could not open"


def collect(inputs):
    files = []
    for item in map(pathlib.Path, inputs):
        if item.is_dir():
            found = sorted(p for p in item.rglob("*") if p.is_file())
            images = [p for p in found if p.suffix.lower() in EXTS]
            if len(found) > len(images):
                print(f"skipped {len(found) - len(images)} file(s) that are not JPG, PNG or BMP in {item.name}")
            files += images
        elif not item.is_file():
            sys.exit(f"not found: {item}")
        elif item.suffix.lower() in EXTS:
            files.append(item)
        else:
            print(f"skipped (not a JPG, PNG or BMP image): {item.name}")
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
        paths = [pathlib.Path(p) for p in re.findall(r'"([^"]+)"', line) or [line]]
        missing = [p for p in paths if not p.exists()]
        if not missing:
            return paths
        print(f"Not found: {missing[0]}")


def add_banner(image, text, color):
    """Return the image with a coloured result line above it."""
    height = max(36, min(image.width // 18, image.height // 8))
    font = ImageFont.load_default(size=height * 0.55)
    while font.size > 8 and font.getlength(text) > image.width - 16:
        font = ImageFont.load_default(size=font.size - 1)
    out = Image.new("RGB", (image.width, image.height + height), color)
    ImageDraw.Draw(out).text((8, height / 2), text, fill="white", font=font, anchor="lm")
    out.paste(image, (0, height))
    return out


def classify(model, image, threshold):
    p, _ = crack_model.predict_image(model, image)
    cracked = p >= threshold
    label = "Cracked" if cracked else "Not cracked"
    if image.width < 512:
        image = image.resize((512, round(image.height * 512 / image.width)), Image.BICUBIC)
    color = (RED if p >= SURE else ORANGE) if cracked else GREEN
    return p, label, add_banner(image, f"{label}  (crack probability {p:.1%})", color)


def scan(model, objects, image, tile, threshold):
    """Mark every tile whose crack probability reaches the threshold."""
    grid, boxes = crack_model.scan_tiles(model, image, tile=tile)
    probs = grid.ravel()
    hits = [i for i, p in enumerate(probs) if p >= threshold]
    names = dict.fromkeys(hits, "")
    if objects and hits:
        names = dict(zip(hits, objects.tile_objects(image, [boxes[i] for i in hits])))

    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    width = max(3, image.width // 700)
    font = ImageFont.load_default(size=max(14, tile // 11))
    # Blue first, so that red and orange stay on top where tiles touch.
    for i in sorted(hits, key=lambda i: not names[i]):
        color = BLUE if names[i] else RED if probs[i] >= SURE else ORANGE
        draw.rectangle(boxes[i], outline=color, width=width)
        if names[i]:
            corner = (boxes[i][0] + width, boxes[i][1] + width)
            draw.rectangle(draw.textbbox(corner, names[i], font=font), fill=color)
            draw.text(corner, names[i], fill="white", font=font)

    cracked = [float(probs[i]) for i in hits if not names[i]]
    sure = sum(p >= SURE for p in cracked)
    other = len(hits) - len(cracked)
    label = f"{len(cracked)} of {grid.size} tiles cracked"
    color = RED if sure else ORANGE if cracked else GREEN
    banner = f"{label}  ({sure} at 90% or more)" + (f"   Blue: {other} on other objects" if other else "")
    # With no cracked tile left, report the highest probability below the threshold.
    top = max(cracked) if cracked else max((float(p) for p in probs if p < threshold), default=0.0)
    if cracked:
        meaning = f"{len(cracked)} of {grid.size} squares look cracked: {sure} red, {len(cracked) - sure} orange."
    else:
        meaning = f"None of the {grid.size} squares looks cracked."
    if other:
        meaning += f" {other} blue on other objects, not counted."
    return top, label, other, meaning, add_banner(marked, banner, color)


def save_table(path, rows, total):
    """Write the summary and one line per image, most suspicious first. False if the file is locked."""
    results = [row[1] for row in rows]
    lines = [
        ["SUMMARY"],
        ["Images checked", f"{len(rows)} of {total}"],
        [LIKELY, results.count(LIKELY), "Red, 90% or more. Look at these first."],
        [POSSIBLE, results.count(POSSIBLE), "Orange, below 90%. Not sure, check by eye."],
        [NO_CRACK, results.count(NO_CRACK), "Green. A crack can still be missed."],
        [UNREAD, results.count(UNREAD), "The file is damaged or is not an image."],
        ["Note", "The marks can be wrong, for example on cables, edges and shadows. Always check by eye."],
        [],
        ["Result", "Crack chance", "Image", "Result image", "What it means"],
    ]
    for p, result, image, meaning, marked in sorted(rows, key=lambda row: -row[0]):
        lines.append([result, f"{p:.1%}" if p >= 0 else "", image, marked, meaning])
    try:
        with open(path, "w", newline="", encoding="utf-8-sig") as table:
            csv.writer(table).writerows(lines)
    except PermissionError:  # open in Excel
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Crack / no-crack classifier (MobileNetV2)")
    ap.add_argument("inputs", nargs="*", help="images or folders (default: put_images_here)")
    ap.add_argument("--threshold", type=float, default=0.5, help="crack probability that counts as cracked")
    ap.add_argument("--scan", type=int, metavar="PIXELS", help="check every image tile by tile")
    ap.add_argument("--auto", action="store_true", help="scan large images, classify small ones as a whole")
    ap.add_argument("--no-objects", action="store_true", help="do not separate other objects in scanned images")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--open", action="store_true", help="save in a new dated subfolder and open it")
    a = ap.parse_args()

    files = collect(a.inputs or choose_inputs())
    out = pathlib.Path(a.out)
    if a.open:
        out = out / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} image(s). Loading the model ...", flush=True)
    model = crack_model.load_model()
    objects = None

    digits = max(3, len(str(len(files))))
    rows = []
    for number, path in enumerate(files, 1):
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            print(f"[{number}/{len(files)}] {path.name:<28} could not be read: {error}")
            rows.append((-1.0, UNREAD, path.name, "The file could not be opened.", ""))
            save_table(out / "results.csv", rows, len(files))
            continue
        tile = a.scan or (AUTO_TILE if a.auto and min(image.size) >= AUTO_SCAN_FROM else None)
        other = 0
        if tile:
            if objects is None and not a.no_objects:
                objects = scene_objects.SceneObjects()
            p, label, other, meaning, marked = scan(model, objects, image, tile, a.threshold)
        else:
            p, label, marked = classify(model, image, a.threshold)
            meaning = "Small image, so one answer for the whole image."
        result = NO_CRACK if p < a.threshold else LIKELY if p >= SURE else POSSIBLE
        name = f"{number:0{digits}d}_{path.stem}_result.jpg"
        marked.save(out / name, quality=92)
        rows.append((p, result, path.name, meaning, name))
        save_table(out / "results.csv", rows, len(files))
        print(f"[{number}/{len(files)}] {path.name:<28} {'highest tile' if tile else 'crack probability'} {p:6.1%}   {label}"
              + (f", {other} on other objects" if other else ""), flush=True)

    if not save_table(out / "results.csv", rows, len(files)):
        save_table(out / "results_final.csv", rows, len(files))
        print("results.csv is open in another program, so the full table is in results_final.csv")
    results = [row[1] for row in rows]
    cracked, unread = results.count(LIKELY) + results.count(POSSIBLE), results.count(UNREAD)
    print(f"\n{cracked} of {len(files)} image(s) with a possible crack"
          + (f", {unread} could not be read" if unread else ""))
    print(f"saved in {out.resolve()}")
    if a.open and sys.platform == "win32":
        os.startfile(out.resolve())


if __name__ == "__main__":
    main()
