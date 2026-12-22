---
model_name: crack_mobilenetv2
task: image-classification
library_name: keras
base_model: MobileNetV2 (ImageNet weights)
model_file: models/crack_mobilenetv2.keras
classes: [cracked, not_cracked]
input_shape: [224, 224, 3]
parameters: 2422210
python: ">=3.11,<3.14"
metrics_file: models/metrics.json
test_accuracy: 0.9192
test_f1_cracked: 0.918
---

# MobileNetV2 crack classifier

Classifies a close-up photo of a concrete or wall surface as `cracked` or `not_cracked`.
It gives one answer per image. It does not output crack location, length or width.

Documents in Thai: `docs/Model_Description_TH.pdf` (model details), `README_TH.txt` (setup steps),
`docs/Note_original_repo_limitations.txt` (why the original repository could not be used directly).

## Files

| Path | Purpose |
|---|---|
| `models/crack_mobilenetv2.keras` | Trained model, Keras 3 format |
| `models/metrics.json` | Test results |
| `models/scene_objects/` | SegFormer-B0 (ADE20K, ONNX) that separates other objects; non-commercial license in `LICENSE.txt` |
| `start_here.bat` | Windows launcher; runs `predict.py --auto --open` |
| `put_images_here/` | Input folder that is read when no image is given |
| `scripts/predict.py` | Prediction |
| `scripts/scene_objects.py` | Finds people, plants, sky, vehicles, signs and menus in large images |
| `scripts/crack_model.py` | Helpers: `load_model`, `predict_image`, `scan_tiles` |
| `scripts/train.py` | Train from ImageNet weights; saves `models/crack_mobilenetv2_new.keras`, the supplied model is kept |
| `scripts/finetune.py` | Continue training from this model |
| `scripts/evaluate.py` | Measure on labelled images |

## Windows without commands

Install 64-bit Python 3.11 to 3.13 (not 3.14 or later) and extract the zip. Copy images
into `put_images_here/` and double-click `start_here.bat`. The first run installs the libraries in
`%LOCALAPPDATA%\crack_mnv2`. If the folder is empty, the window asks for the path of an image or folder, which avoids
copying large sets. Dropping images or a folder on the file also works. The results folder opens at the end.

## Manual setup

Tested on Windows 11 with Python 3.13 and on Linux with Python 3.12. Needs about 2 GB of disk space.
On Windows, extract to a short path such as `C:\crack_test`. If the path of this folder is longer than about
70 characters, installing TensorFlow can fail when Windows long paths are disabled.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate.bat    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Commands

Run from this folder.

```bash
python scripts/predict.py --auto                  # images in put_images_here/, or asks for a path
python scripts/predict.py photo.jpg               # own image or folder
python scripts/predict.py photo.jpg --auto        # scan if large, classify if small
python scripts/predict.py photo.jpg --scan 256    # large image, 256 px tiles
python scripts/evaluate.py --data my_data
python scripts/finetune.py --data my_data --out models/crack_mobilenetv2_ft.keras --epochs 10
```

`scripts/predict.py` writes `results.csv` and one marked image per input to `results/`. The CSV starts with a
summary of 8 lines and an empty line, then a table: `Result`, `Crack chance`, `Image`, `Result image`,
`What it means`, most suspicious image first.
Default threshold is 0.5 (`--threshold`). Marks are red from 0.9 and orange between the threshold and 0.9.
`--auto` scans images whose shorter side is at least 512 px in 256 px tiles and classifies smaller ones as a whole.
In scanned images, blue marks are hits on other objects (named in the image). They are not counted as cracks. Ground
(roads, floors, soil) is also blue in such views, because the project covers buildings only. `results.csv`
mentions them in the `What it means` column. This runs only when the image is clearly a view of a building with its
surroundings, because the object model misreads close-ups of concrete. `--no-objects` turns it off.
`--open` saves to a new dated subfolder and opens it on Windows.

Labelled data layout:

```
my_data/cracked/*.jpg
my_data/not_cracked/*.jpg
```

## Model input and output

- Input: `float32`, shape `(N, 224, 224, 3)`, RGB, values 0 to 255. Do not normalise; the model rescales to -1..1 itself.
- Output: `float32`, shape `(N, 2)`, softmax probabilities `[cracked, not_cracked]`.

```python
import keras
import numpy as np
from PIL import Image

model = keras.models.load_model("models/crack_mobilenetv2.keras")
image = Image.open("photo.jpg").convert("RGB").resize((224, 224), Image.BILINEAR)
batch = np.asarray(image, dtype="float32")[None]
p_cracked = float(model.predict(batch, verbose=0)[0, 0])
print(p_cracked)
```

## Architecture

Rescaling, MobileNetV2 without its top (global average pooling, 1280 values), Dropout 0.3,
Dense 128 ReLU, Dropout 0.3, Dense 2 softmax.

## Training data

| Dataset | Cracked | Not cracked |
|---|---|---|
| SDNET2018, walls only | 3851 | 3851 |
| Concrete Crack Images for Classification | 2500 | 2500 |

Random split per image: 8892 train, 1905 validation, 1905 test.

## Test results

| Test set | Images | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| All | 1905 | 0.9192 | 0.9504 | 0.8877 | 0.9180 |
| Concrete | 747 | 0.9946 | 0.9897 | 1.0000 | 0.9948 |
| Wall | 1158 | 0.8705 | 0.9207 | 0.8137 | 0.8639 |

Precision, recall and F1 are for the `cracked` class.

## Limitations

- The SDNET2018 wall images were cut from only 72 photos and split at random, so patches of the same wall
  may be in both training and test sets. Real accuracy may be lower.
- About 19% of cracked wall images in the test set are missed.
- On 25 screenshots of laser-scan data from this project, the model flagged about 41% of the image area on average,
  with no confirmed crack. Other objects are now marked blue, but branches and cables in front of walls,
  railings, building edges and shadows can still be marked red or orange.
  Use close-up photos or crop to the wall surface.
- Screening aid only. It does not replace an engineer's inspection.

## Sources

- Approach: Alex Cheng, Deficiency Detection, https://github.com/alexwcheng/crack-detection
- MobileNetV2: Sandler et al., CVPR 2018
- SDNET2018: https://doi.org/10.15142/T3TD19 (CC BY 4.0)
- SegFormer: Xie et al., NeurIPS 2021, https://github.com/NVlabs/SegFormer; ONNX file from
  https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512 (NVIDIA license, research or evaluation only)
- Concrete Crack Images for Classification: https://doi.org/10.17632/5y9wdsg2zt.2 (CC BY 4.0)
