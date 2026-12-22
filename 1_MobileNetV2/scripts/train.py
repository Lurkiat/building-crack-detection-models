"""Train the crack / no-crack classifier.

Transfer learning with MobileNetV2 (ImageNet weights):
  1. Embed every image once with the frozen MobileNetV2 base.
  2. Train a small classification head on the embeddings.
  3. Join base + head into one Keras model and save it.

Expected data layout (any images, any size):
  DATA_DIR/cracked/*.jpg
  DATA_DIR/not_cracked/*.jpg

Usage:
  python scripts/train.py --data DATA_DIR --out models/crack_mobilenetv2_new.keras

The default --out is a new file, so the supplied model and its metrics.json are not overwritten.
"""
import argparse
import json
import pathlib

import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = 224
CLASSES = ["cracked", "not_cracked"]


def list_images(root):
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        files = sorted(
            p for p in (root / cls).rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        paths += [str(p) for p in files]
        labels += [idx] * len(files)
    return np.array(paths), np.array(labels)


def load(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img  # 0..255 float; the model rescales internally


def build_base():
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)  # MobileNetV2 expects -1..1
    base = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg"
    )
    base.trainable = False
    return keras.Model(inp, base(x), name="feature_extractor")


def embed(extractor, paths, batch=64):
    ds = tf.data.Dataset.from_tensor_slices(paths).map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return extractor.predict(ds, verbose=1)


def image_ds(paths, labels, training, batch=32):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def evaluate(prob, y):
    pred = prob.argmax(1)
    tp = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 1) & (y == 0)).sum())
    fp = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 1) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    return {
        "test_images": int(y.size),
        "accuracy": round(float((pred == y).mean()), 4),
        "crack_precision": round(precision, 4),
        "crack_recall": round(recall, 4),
        "crack_f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        "confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
    }


def build_head(dim):
    inp = keras.Input((dim,))
    x = keras.layers.Dropout(0.3)(inp)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name="head")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/crack_mobilenetv2_new.keras")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--finetune-epochs", type=int, default=12,
                    help="epochs of fine-tuning the top of MobileNetV2 (0 = skip)")
    ap.add_argument("--finetune-lr", type=float, default=1e-4)
    ap.add_argument("--unfreeze", type=int, default=60, help="number of top MobileNetV2 layers to fine-tune")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    paths, labels = list_images(pathlib.Path(args.data))
    order = rng.permutation(len(paths))
    paths, labels = paths[order], labels[order]
    n = len(paths)
    n_test, n_val = int(n * 0.15), int(n * 0.15)
    splits = {
        "test": slice(0, n_test),
        "val": slice(n_test, n_test + n_val),
        "train": slice(n_test + n_val, n),
    }
    print({k: int(labels[s].size) for k, s in splits.items()}, "images")

    extractor = build_base()
    feats = embed(extractor, paths)

    head = build_head(feats.shape[1])
    head.compile(optimizer=keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(
        feats[splits["train"]], labels[splits["train"]],
        validation_data=(feats[splits["val"]], labels[splits["val"]]),
        epochs=args.epochs, batch_size=64,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=2,
    )

    print("head only:", json.dumps(evaluate(head.predict(feats[splits["test"]], verbose=0),
                                             labels[splits["test"]])))

    # Join feature extractor + head into one model.
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    model = keras.Model(inp, head(extractor(inp)), name="crack_classifier")

    if args.finetune_epochs > 0:
        # Unfreeze the last blocks of MobileNetV2 (BatchNorm stays frozen).
        base = extractor.layers[-1]
        base.trainable = True
        for layer in base.layers[:-args.unfreeze]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
        aug = keras.Sequential([
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.1),
            keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
            keras.layers.RandomContrast(0.15),
        ], name="augment")
        t_in = keras.Input((IMG_SIZE, IMG_SIZE, 3))
        trainer = keras.Model(t_in, model(aug(t_in)))
        trainer.compile(optimizer=keras.optimizers.Adam(args.finetune_lr),
                        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        trainer.fit(
            image_ds(paths[splits["train"]], labels[splits["train"]], True),
            validation_data=image_ds(paths[splits["val"]], labels[splits["val"]], False),
            epochs=args.finetune_epochs,
            callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
            verbose=2,
        )

    test_paths, y = paths[splits["test"]], labels[splits["test"]]
    metrics = evaluate(model.predict(image_ds(test_paths, y, False), verbose=0), y)
    # Per-source breakdown when file names carry a source prefix (e.g. wall_, concrete_).
    prob = model.predict(image_ds(test_paths, y, False), verbose=0)
    sources = np.array([pathlib.Path(p).name.split("_")[0] for p in test_paths])
    if len(set(sources)) > 1:
        metrics["by_source"] = {s: evaluate(prob[sources == s], y[sources == s])
                                for s in sorted(set(sources))}
    print(json.dumps(metrics, indent=2))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
