"""Continue training the crack model on your own labelled images.

  pip install -r requirements-finetune.txt
  python scripts/finetune.py --data my_data/data.yaml --epochs 50

Uses the same data layout as evaluate.py. An NVIDIA GPU is strongly recommended.
The original model file is not changed. The best epoch on the validation images is saved.
"""
import argparse
import random
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from onnx import TensorProto, helper, numpy_helper

from evaluate import list_images, read_mask
from opencrack_model import TILE, OpenCrack

ROOT = Path(__file__).resolve().parent.parent


class CrackNet(torch.nn.Module):
    """The OpenCrack U-Net. Returns crack score minus background score for each pixel."""

    def __init__(self):
        super().__init__()
        self.n = PlainConvUNet(
            input_channels=3, n_stages=7, features_per_stage=[32, 64, 128, 256, 512, 512, 512],
            conv_op=torch.nn.Conv2d, kernel_sizes=3, strides=[1, 2, 2, 2, 2, 2, 2], n_conv_per_stage=[2] * 7,
            num_classes=2, n_conv_per_stage_decoder=[2] * 6, conv_bias=True, norm_op=torch.nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=torch.nn.LeakyReLU, nonlin_kwargs={"inplace": True},
            deep_supervision=False)

    def forward(self, x):
        y = self.n(x)
        return y[:, 1] - y[:, 0]


def load_net(path):
    """Build the network and fill it with the weights stored in the ONNX file."""
    stored = {t.name.removesuffix("_half"): numpy_helper.to_array(t) for t in onnx.load(str(path)).graph.initializer}
    net = CrackNet()
    # The lower-resolution output layers are only used in nnU-Net's own training, so the file does not have them.
    missing = [k for k, _ in net.named_parameters() if k not in stored and ".seg_layers." not in k]
    if missing:
        sys.exit(f"{path} is not an OpenCrack model file ({missing[0]} is missing)")
    with torch.no_grad():
        for k, p in net.named_parameters():
            if k in stored:
                p.copy_(torch.from_numpy(stored[k].astype(np.float32)))
    return net


def save_onnx(net, path):
    """Save as ONNX with half-size weights, the same format as the original file."""
    net = net.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(net, (torch.zeros(2, 3, TILE, TILE),), str(path), input_names=["image"],
                          output_names=["crack_logit"], opset_version=17, dynamo=False,
                          dynamic_axes={"image": {0: "batch"}, "crack_logit": {0: "batch"}})
    model = onnx.load(str(path))
    graph, casts = model.graph, []
    tensors, nodes = list(graph.initializer), list(graph.node)
    del graph.initializer[:], graph.node[:]
    for t in tensors:
        if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 64:
            graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16),
                                                             t.name + "_half"))
            casts.append(helper.make_node("Cast", [t.name + "_half"], [t.name], to=TensorProto.FLOAT))
        else:
            graph.initializer.append(t)
    graph.node.extend(casts + nodes)
    onnx.save(model, str(path))


def load_pairs(data, split):
    pairs = []
    for path in list_images(data, split):
        img = cv2.imread(str(path))
        pairs.append((img, read_mask(path, *img.shape[:2])))
    return pairs


def crop(img, mask):
    """One random 256 px training tile. Half of the tiles are placed on a crack."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb - rgb.mean((0, 1))) / np.maximum(rgb.std((0, 1)), 1e-8)
    h, w = mask.shape
    ph, pw = max(TILE - h, 0), max(TILE - w, 0)
    if ph or pw:
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)))
        mask = np.pad(mask, ((0, ph), (0, pw)))
        h, w = mask.shape
    y, x = random.randint(0, h - TILE), random.randint(0, w - TILE)
    if random.random() < 0.5 and mask.any():
        ys, xs = np.nonzero(mask)
        k = random.randrange(len(ys))
        y = min(max(ys[k] - random.randrange(TILE), 0), h - TILE)
        x = min(max(xs[k] - random.randrange(TILE), 0), w - TILE)
    rgb, mask = rgb[y:y + TILE, x:x + TILE], mask[y:y + TILE, x:x + TILE]
    turn = random.randrange(4)
    rgb, mask = np.rot90(rgb, turn), np.rot90(mask, turn)
    if random.random() < 0.5:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
    rgb = rgb * random.uniform(0.8, 1.2) + random.uniform(-0.2, 0.2)
    return rgb.transpose(2, 0, 1).copy(), mask.astype(np.float32).copy()


def loss_fn(logit, truth):
    """Dice + cross-entropy, the loss nnU-Net uses."""
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * truth).sum() + 1) / (p.sum() + truth.sum() + 1)
    return dice + torch.nn.functional.binary_cross_entropy_with_logits(logit, truth)


def iou(path, pairs):
    model, hit, union = OpenCrack(path), 0, 0
    for img, mask in pairs:
        found = model.probability(img) > 0.5
        hit, union = hit + int((found & (mask > 0)).sum()), union + int((found | (mask > 0)).sum())
    return hit / max(union, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml of a YOLO segmentation dataset (needs train and val)")
    ap.add_argument("--weights", default=str(ROOT / "models" / "opencrack_nnunet.onnx"), help="starting model")
    ap.add_argument("--out", default=str(ROOT / "models" / "opencrack_nnunet_ft.onnx"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16, help="lower this if memory runs out")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out = Path(a.out)
    if out.resolve() == Path(a.weights).resolve():
        sys.exit("--out must be a different file from --weights")
    out.parent.mkdir(parents=True, exist_ok=True)
    train, val = load_pairs(a.data, "train"), load_pairs(a.data, "val")
    steps = max(4 * len(train) // a.batch, 1)
    net = load_net(a.weights).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    plan = torch.optim.lr_scheduler.PolynomialLR(opt, a.epochs * steps, 0.9)
    start = best = iou(a.weights, val)
    saved, trial = False, out.with_name(out.stem + "_last.onnx")
    print(f"{len(train)} training and {len(val)} validation images, {steps} steps per epoch on {a.device}")
    print(f"starting model: validation IoU {start:.4f}", flush=True)
    for epoch in range(1, a.epochs + 1):
        net.to(a.device).train()
        total = 0.0
        for _ in range(steps):
            tiles, masks = zip(*(crop(*random.choice(train)) for _ in range(a.batch)))
            loss = loss_fn(net(torch.from_numpy(np.stack(tiles)).to(a.device)),
                           torch.from_numpy(np.stack(masks)).to(a.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12)
            opt.step()
            plan.step()
            total += loss.item()
        save_onnx(net, trial)
        score = iou(trial, val)
        if score > best:
            best, saved = score, True
            trial.replace(out)
        print(f"epoch {epoch}/{a.epochs}: loss {total / steps:.4f}, validation IoU {score:.4f}", flush=True)
    trial.unlink(missing_ok=True)
    print(f"\nsaved {out} (validation IoU {start:.4f} -> {best:.4f})" if saved else
          "\nNo epoch was better than the starting model, so nothing was saved.")


if __name__ == "__main__":
    main()
