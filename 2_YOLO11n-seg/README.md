---
model_name: crack_yolo11n_seg
task: instance-segmentation
library_name: ultralytics
base_model: yolo11n-seg.pt (COCO weights)
model_file: models/crack_yolo11n_seg.pt
classes: [crack]
input_size: 640
parameters: 2857651
python: ">=3.11,<3.14"
license: AGPL-3.0
metrics_file: models/metrics.json
test_mask_map50: 0.489
test_pixel_iou: 0.590
epochs_trained: 6
---

# YOLO11n-seg crack segmentation

Marks the pixels of each crack in a close-up photo of a wall or concrete surface, and measures its length and width.

Documents in Thai: `docs/Model_Description_TH.pdf` (model details), `README_TH.txt` (setup steps).

## Files

| Path | Purpose |
|---|---|
| `models/crack_yolo11n_seg.pt` | Trained model, Ultralytics format |
| `models/metrics.json` | Validation and test results |
| `start_here.bat` | Windows launcher; runs `predict.py --tile auto --open` |
| `put_images_here/` | Input folder that is read when no image is given |
| `scripts/predict.py` | Mark and measure cracks, with tiling for large images |
| `scripts/evaluate.py` | Measure on labelled images |
| `scripts/finetune.py` | Continue training from this model |
| `scripts/crack_yolo.py` | Project script: training, detection, crack measurement (used by `predict.py`) |
| `docs/LICENSE_AGPL-3.0.txt` | License of Ultralytics YOLO11 |

## Windows without commands

Install 64-bit Python 3.11 to 3.13 (not 3.14 or later) and extract the zip. Copy images into `put_images_here/`
and double-click `start_here.bat`. The first run installs the libraries in `%LOCALAPPDATA%\crack_yolo`.
If the folder is empty, the window asks for the path of an image or folder, which avoids copying large sets.
Dropping images or a folder on the file also works (avoid `&` in file names then).
Each run saves to a new dated folder in `results/` and opens it. Images longer than 1100 px are checked in 640 px tiles.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate.bat    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, unzip to a short path such as `C:\crack_yolo`. A long folder path can make the install fail.

On Windows this installs CPU-only PyTorch. For an NVIDIA GPU, first install PyTorch with the command from
https://pytorch.org/get-started/locally/

## Commands

Run from this folder.

```bash
python scripts/predict.py --tile auto                      # images in put_images_here/, or asks for a path
python scripts/predict.py photo.jpg                        # own image or folder
python scripts/predict.py photo.jpg --tile 640             # large image, 640 px tiles
python scripts/predict.py my_folder --tile auto            # tiles only for images longer than 1100 px
python scripts/predict.py photo.jpg --mm-per-px 0.25       # sizes in millimetres
python scripts/evaluate.py --data my_data/data.yaml
python scripts/evaluate.py                                 # crack-seg test split, downloads 92 MB
python scripts/finetune.py --data my_data/data.yaml --epochs 50 --device 0
```

`scripts/predict.py` writes `results.csv`, `measurements.csv` and one marked image per input to `results/`.
`results.csv` starts with a summary block, then an empty line, then one line per image, highest confidence first.
"Likely crack" means confidence 0.5 or more. `measurements.csv` is a plain table with one line per numbered box.
If `results.csv` is open in Excel during a run, the full table is saved as `results_final.csv`.
Default confidence threshold is 0.25 (`--conf`). `finetune.py` writes `models/crack_yolo11n_seg_ft.pt`.
Use the default 50 epochs or a similar number: a single epoch on 8 images made the model much worse
(pixel IoU 0.80 to 0.31 on 3 validation images). Compare both models with `evaluate.py` before using the new one.

Labelled data layout:

```
my_data/data.yaml
my_data/images/{train,val,test}/*.jpg
my_data/labels/{train,val,test}/*.txt
```

`data.yaml`, with paths relative to its own folder:

```yaml
train: images/train
val: images/val
test: images/test
names:
  0: crack
```

Each label line is one crack polygon: `0 x1 y1 x2 y2 ...`, with coordinates divided by image width and height.
An image without cracks has an empty label file.

## Use from Python

```python
from ultralytics import YOLO

model = YOLO("models/crack_yolo11n_seg.pt")
result = model.predict("photo.jpg", conf=0.25, retina_masks=True)[0]
if result.masks is not None:
    masks = result.masks.data.cpu().numpy() > 0.5   # (cracks, height, width)
    confidence = result.boxes.conf.tolist()         # one value per crack
```

## Training

- Data: Ultralytics crack-seg, 3717 train, 200 validation, 112 test images. The training images come from
  1238 source images, judging by file names; none of those names appears in validation or test.
- Start: `yolo11n-seg.pt` (COCO). 6 epochs on CPU, image size 640, batch 16, AdamW, initial learning rate 0.002.
- Validation results were still rising at epoch 6, so more training is likely to help.

## Results

| Split | Images | Box mAP50 | Mask precision | Mask recall | Mask mAP50 | Mask mAP50-95 | Pixel IoU |
|---|---|---|---|---|---|---|---|
| Validation | 200 | 0.734 | 0.734 | 0.655 | 0.619 | 0.195 | 0.602 |
| Test | 112 | 0.626 | 0.678 | 0.568 | 0.489 | 0.168 | 0.590 |

Pixel IoU uses confidence 0.25 and all crack pixels of the split together.

## Limitations

- Every training image contains a crack, so the model has not learned from crack-free images.
- On 25 point cloud screenshots from this project it marked 1.15% of the image area on average, mostly window frames,
  railings, posts and branches, with no confirmed crack.
- It can miss faint cracks.
- Length and width come from the mask and have not been checked against site measurements.
  Width on thin cracks is probably too large. The `severity` limits in `crack_yolo.py` are rough values, not a standard.
- Screening aid only. It does not replace an engineer's inspection.

## Sources and license

- Ultralytics YOLO11: https://github.com/ultralytics/ultralytics (AGPL-3.0). This model is trained from its weights,
  so AGPL-3.0 applies to it.
- Crack Segmentation Dataset: https://docs.ultralytics.com/datasets/segment/crack-seg (Public Domain Mark 1.0)
