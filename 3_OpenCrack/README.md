---
model_name: opencrack_nnunet
task: semantic-segmentation
library_name: onnxruntime
architecture: nnU-Net v2, 2D PlainConvUNet, 7 stages
model_file: models/opencrack_nnunet.onnx
classes: [background, crack]
input_size: 256 px tiles, any image size
parameters: 33472396
python: ">=3.11,<3.14"
license: CC-BY-4.0
source: https://huggingface.co/fadeevla/opencrack-nnunet
trained_by_project: false
metrics_file: models/metrics.json
test_pixel_iou: 0.533
---

# OpenCrack nnU-Net crack segmentation

Marks the pixels of each crack in a close-up photo of a wall or concrete surface, and measures its length and width.
The model was trained by V. A. Fadeev (OpenCrack). This project did not train it; it converted the file to ONNX,
measured it on crack-seg and added the scripts.

Documents in Thai: `docs/Model_Description_TH.pdf` (model details), `README_TH.txt` (setup steps).

## Files

| Path | Purpose |
|---|---|
| `models/opencrack_nnunet.onnx` | OpenCrack model, converted to ONNX, weights stored as float16 |
| `models/metrics.json` | Test results |
| `start_here.bat` | Windows launcher; runs `predict.py --open` |
| `put_images_here/` | Input folder that is read when no image is given |
| `scripts/predict.py` | Mark and measure cracks |
| `scripts/opencrack_model.py` | Runs the model and measures cracks (used by the other scripts) |
| `scripts/evaluate.py` | Measure on labelled images |
| `scripts/finetune.py` | Continue training from this model |
| `requirements-finetune.txt` | Extra libraries for `finetune.py` |
| `docs/LICENSE_CC-BY-4.0.txt` | License, credit and list of changes |

## Windows without commands

Install 64-bit Python 3.11 to 3.13 (not 3.14 or later) and extract the zip. Copy images into `put_images_here/`
and double-click `start_here.bat`. The first run installs the libraries in `%LOCALAPPDATA%\crack_opencrack`.
If the folder is empty, the window asks for the path of an image or folder, which avoids copying large sets.
Dropping images or a folder on the file also works (avoid `&` in file names then).
Each run saves to a new dated folder in `results/` and opens it.
If the window says that the Microsoft Visual C++ runtime is missing, install
https://aka.ms/vs/17/release/vc_redist.x64.exe

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate.bat    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch and nnU-Net are not needed to find cracks.

## Commands

Run from this folder.

```bash
python scripts/predict.py                                  # images in put_images_here/, or asks for a path
python scripts/predict.py photo.jpg                        # own image or folder
python scripts/predict.py photo.jpg --mm-per-px 0.25       # sizes in millimetres
python scripts/predict.py photo.jpg --fine                 # more overlap between tiles, twice as slow
python scripts/evaluate.py --data my_data/data.yaml
pip install -r requirements-finetune.txt
python scripts/finetune.py --data my_data/data.yaml --epochs 50
```

`scripts/predict.py` writes `results.csv`, `measurements.csv` and one marked image per input to `results/`.
`results.csv` starts with a summary block, then an empty line, then one line per image, highest confidence first.
`measurements.csv` is a plain table with one line per numbered box.
If `results.csv` is open in Excel during a run, the full table is saved as `results_final.csv`.

A pixel is marked when its crack probability is above 0.5. The confidence of a mark is the average probability of its
pixels, so it is always between 0.5 and 1 and cannot be compared with YOLO confidence. "Likely crack" means 0.9 or more:
on the 312 crack-seg validation and test images, 98% of the marks at 0.9 or more were on a labelled crack (269 marks),
against 48% of the marks below 0.9 (259 marks).
Marks smaller than 30 pixels are dropped.

The 256 px tiles are 192 px apart; `--fine` uses 128 px, the nnU-Net setting.
Measured time for one 3024 x 1964 px image: about 2 minutes on a laptop (AMD Ryzen 5 3500U, 6 GB RAM) and 13 s on a
4-core server. Time grows with the number of pixels. A GPU is not used.

Labelled data has the YOLO segmentation layout, so one labelled set works for YOLO11n-seg and OpenCrack:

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

`finetune.py` writes `models/opencrack_nnunet_ft.onnx`, and only when an epoch beats the starting model on the
validation images. Test it with `evaluate.py --weights` before using it.

## Use from Python

```python
import sys
sys.path.insert(0, "scripts")
import cv2
from opencrack_model import OpenCrack

model = OpenCrack("models/opencrack_nnunet.onnx")
probability = model.probability(cv2.imread("photo.jpg"))   # (height, width), 0 to 1
mask = probability > 0.5
```

## Training (by the OpenCrack author)

- Data: 40,823 training and 8,708 validation images, counted from the author's split file. The author combined
  32 public datasets (roads, concrete, masonry, facades, bridges). SDNET2018 and CCIC add crack-free images.
- nnU-Net v2 from random weights, about 500 epochs, 256 px tiles, batch 49, one fold.
- The author's page says about 92.5 M parameters. Counting each weight in the released file once gives 33.5 M.

## Results

| Data | Images | Pixel IoU | Precision | Recall | Source |
|---|---|---|---|---|---|
| crack-seg test | 112 | 0.533 | 0.796 | 0.617 | Measured here |
| crack-seg test, `--fine` | 112 | 0.537 | 0.797 | 0.621 | Measured here |
| crack-seg validation | 200 | 0.545 | 0.827 | 0.615 | Measured here |
| OpenCrack test | 6910 | 0.539 (mean per image) | - | - | Author |
| PaveSafe wide road scenes | 730 | 0.142 (mean per image) | - | - | Author |

The first rows were measured with `scripts/evaluate.py`: all crack pixels of the split together, probability above 0.5.
crack-seg and the OpenCrack training data are both collected from public crack images, so shared images cannot be ruled out.
On 5 images the ONNX model with `--fine` marked exactly the same pixels as the original checkpoint in nnU-Net 2.9 (no mirroring).

## Limitations

- Made for close-up photos. The author reports a large drop on wide scenes.
- On 25 point cloud screenshots from this project it marked 0.23% of the image area on average, mostly branches, eaves
  and floor edges, with no confirmed crack.
- The author reports false marks on brick and mortar joints.
- It misses crack pixels: see recall above.
- Length and width come from the mask and have not been checked against site measurements.
  The `severity` limits in `opencrack_model.py` are rough values, not a standard.
- Screening aid only. It does not replace an engineer's inspection.

## Sources and license

- OpenCrack model, V. A. Fadeev, 2026: https://huggingface.co/fadeevla/opencrack-nnunet and
  https://github.com/fadeevla/OpenCrack (CC BY 4.0, credit required)
- nnU-Net: Isensee et al., Nature Methods 18, 203-211 (2021), https://doi.org/10.1038/s41592-020-01008-z
- Crack Segmentation Dataset (testing only): https://docs.ultralytics.com/datasets/segment/crack-seg (Public Domain Mark 1.0)
