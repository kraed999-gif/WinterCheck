"""Train and evaluate a baseline tire-image classifier from the supplied ZIP."""
import hashlib
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
TIRE_ARCHIVE = ROOT / "data" / "tires" / "archive (1).zip"
CLASSES = ("BadTireTread", "GoodTireTread")


def features(raw):
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        rgb = np.asarray(ImageOps.fit(image, (48, 48)), dtype=np.float32) / 255
    grey = rgb.mean(axis=2)
    dy, dx = np.gradient(grey)
    angles = np.arctan2(dy, dx) % np.pi
    magnitude = np.hypot(dx, dy)
    bins = np.minimum((angles * 8 / np.pi).astype(int), 7)
    result = []
    for y in range(0, 48, 12):
        for x in range(0, 48, 12):
            cell = np.s_[y:y + 12, x:x + 12]
            histogram = np.bincount(bins[cell].ravel(), magnitude[cell].ravel(), minlength=8)
            result.extend(histogram / (histogram.sum() + 1e-6))
            result.extend(rgb[cell].mean(axis=(0, 1)))
            result.extend([grey[cell].std(), magnitude[cell].mean()])
    return np.asarray(result)


def train():
    samples = {}
    skipped = 0
    with ZipFile(TIRE_ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if len(parts) != 3 or parts[1] not in CLASSES or not parts[2]:
                continue
            raw = archive.read(name)
            key = hashlib.sha256(raw).hexdigest()
            try:
                vector = features(raw)
            except (OSError, ValueError, Image.DecompressionBombError):
                skipped += 1
                continue
            samples.setdefault(key, []).append((name, CLASSES.index(parts[1]), vector))
    randomizer = random.Random(42)
    training, testing = [], []
    conflicts = sum(len({row[1] for row in group}) > 1 for group in samples.values())
    for label in range(len(CLASSES)):
        rows = [group[0] for group in samples.values() if {row[1] for row in group} == {label}]
        randomizer.shuffle(rows)
        cutoff = round(len(rows) * 0.8)
        training.extend(rows[:cutoff])
        testing.extend(rows[cutoff:])
    x = np.stack([row[2] for row in training])
    y = np.array([row[1] for row in training])
    mean, scale = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / scale
    weights = np.zeros(x.shape[1])
    bias = 0.0
    sample_weight = len(y) / (2 * np.bincount(y)[y])
    for _ in range(650):
        probabilities = 1 / (1 + np.exp(-np.clip(x @ weights + bias, -40, 40)))
        error = (probabilities - y) * sample_weight
        weights -= 0.08 * (x.T @ error / len(y) + 0.04 * weights)
        bias -= 0.08 * error.mean()
    matrix = np.zeros((2, 2), dtype=int)
    for _, label, vector in testing:
        predicted = int(((vector - mean) / scale) @ weights + bias >= 0)
        matrix[label, predicted] += 1
    report = {
        "classes": CLASSES,
        "training": len(training),
        "testing": len(testing),
        "skipped": skipped,
        "conflicting_duplicate_groups": conflicts,
        "confusion_matrix_actual_by_predicted": matrix.tolist(),
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "balanced_accuracy": float(np.mean(matrix.diagonal() / matrix.sum(1))),
    }
    target = ROOT / "model"
    target.mkdir(exist_ok=True)
    np.savez(target / "tire.npz", mean=mean, scale=scale, weights=weights, bias=bias)
    (target / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (target / "split.json").write_text(json.dumps({
        "train": [row[0] for row in training],
        "test": [row[0] for row in testing],
    }, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
