"""Continue training the existing crack_mobilenetv2.keras on your own images.

Data layout (same as train.py):
  DATA_DIR/cracked/*.jpg
  DATA_DIR/not_cracked/*.jpg

  python scripts/finetune.py --data DATA_DIR --model models/crack_mobilenetv2.keras \
      --out models/crack_mobilenetv2_ft.keras --epochs 10
"""
import argparse, json, pathlib, sys
import numpy as np
from tensorflow import keras

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from train import list_images, image_ds, evaluate  # noqa: E402


def unfreeze_top(model, n):
    """Train the head and the top n MobileNetV2 layers; keep the rest and all BatchNorm frozen."""
    base = model.get_layer("feature_extractor").layers[-1]
    model.trainable = True
    base.trainable = True
    cut = len(base.layers) - n
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cut and not isinstance(layer, keras.layers.BatchNormalization)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/crack_mobilenetv2.keras")
    ap.add_argument("--out", default="models/crack_mobilenetv2_ft.keras")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--unfreeze", type=int, default=60, help="number of top MobileNetV2 layers to train")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    paths, labels = list_images(pathlib.Path(a.data))
    if len(paths) == 0:
        sys.exit("no images found in cracked/ and not_cracked/")
    rng = np.random.default_rng(a.seed)
    o = rng.permutation(len(paths)); paths, labels = paths[o], labels[o]
    n = len(paths); n_val = max(int(n * 0.15), 1); n_test = max(int(n * 0.15), 1)
    te, va, tr = slice(0, n_test), slice(n_test, n_test + n_val), slice(n_test + n_val, n)

    model = keras.models.load_model(a.model)
    unfreeze_top(model, a.unfreeze)

    aug = keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
        keras.layers.RandomContrast(0.15),
    ])
    t_in = keras.Input(model.input_shape[1:])
    trainer = keras.Model(t_in, model(aug(t_in)))
    trainer.compile(optimizer=keras.optimizers.Adam(a.lr),
                    loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("before:", evaluate(model.predict(image_ds(paths[te], labels[te], False), verbose=0), labels[te]))
    trainer.fit(image_ds(paths[tr], labels[tr], True),
                validation_data=image_ds(paths[va], labels[va], False),
                epochs=a.epochs, verbose=2,
                callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    m = evaluate(model.predict(image_ds(paths[te], labels[te], False), verbose=0), labels[te])
    print("after:", json.dumps(m, indent=2))
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out); (out.with_suffix(".metrics.json")).write_text(json.dumps(m, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
