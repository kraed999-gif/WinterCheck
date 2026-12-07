"""Train and run an experimental extinguisher detector on real annotated images."""
import argparse
import io
import json
import random
import tarfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from train import TIRE_ARCHIVE

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "extinguisher.npz"


def vector(image):
    pixels = np.asarray(image.resize((12, 16)), dtype=np.float32) / 255
    red = pixels[:, :, 0] - pixels[:, :, 1:].max(axis=2)
    grey = pixels.mean(axis=2)
    dy, dx = np.gradient(grey)
    return np.stack((red, grey, np.abs(dx), np.abs(dy)), axis=-1).reshape(-1)


def overlap(first, second):
    left, top = np.maximum(first[:2], second[:2])
    right, bottom = np.minimum(first[2:], second[2:])
    intersection = max(0, right - left) * max(0, bottom - top)
    return float(intersection / (
        (first[2] - first[0]) * (first[3] - first[1])
        + (second[2] - second[0]) * (second[3] - second[1]) - intersection
    ))


def candidates(image, kind):
    width, height = image.size
    shortest = min(width, height)
    ratios = (0.65, 0.9, 1.15, 1.4) if kind == "triangle" else (0.38, 0.56, 0.78, 1.1)
    for factor in (0.10, 0.15, 0.23, 0.34, 0.5, 0.72, 1.0):
        h = max(3, round(shortest * factor))
        for ratio in ratios:
            w = max(3, round(h * ratio))
            if w > width or h > height:
                continue
            xs = list(range(0, width - w, max(2, round(w * 0.34)))) + [width - w]
            ys = list(range(0, height - h, max(2, round(h * 0.34)))) + [height - h]
            for y in ys:
                for x in xs:
                    yield (x, y, x + w, y + h)


def locate(image, model, kind="extinguisher"):
    image.thumbnail((192, 192))
    width, height = image.size
    boxes = list(candidates(image, kind))
    if not boxes:
        return None, 0.0
    patches = np.stack([vector(image.crop(box)) for box in boxes])
    weights, bias = model
    scores = patches @ weights + bias
    best = int(scores.argmax())
    x1, y1, x2, y2 = boxes[best]
    bounds = (x1 / width, y1 / height, x2 / width, y2 / height)
    return bounds, float(1 / (1 + np.exp(-np.clip(scores[best], -40, 40))))


def load_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((256, 256))
    boxes = []
    for line in (path.parent / "labels" / f"{path.stem}.txt").read_text().splitlines():
        label, x, y, width, height = map(float, line.split())
        if label != 0:
            raise ValueError(f"Unknown class in {path.name}")
        boxes.append((x - width / 2, y - height / 2, x + width / 2, y + height / 2))
    return image, boxes


def load_triangle_samples():
    samples = []
    with tarfile.open(ROOT / "data" / "triangle-source.download") as archive:
        names = sorted(name for name in archive.getnames() if "/image/" in name)
        for name in names:
            with archive.extractfile(name) as raw:
                image = Image.open(raw).convert("RGB")
            with archive.extractfile(name.replace("/image/", "/mask/")) as raw:
                mask = Image.open(raw).convert("L").point(lambda value: 255 if value >= 128 else 0)
            box = mask.getbbox()
            if mask.size != image.size or box is None:
                raise ValueError(f"Invalid mask: {name}")
            samples.append((Path(name).name, image.crop(box), mask.crop(box)))
    return samples


def composite(samples, backgrounds, randomizer):
    result = []
    for name, object_image, mask in samples:
        background = randomizer.choice(backgrounds).copy()
        width, height = background.size
        factor = randomizer.uniform(0.20, 0.50) * min(width, height) / max(object_image.size)
        w, h = (max(4, round(dim * factor)) for dim in object_image.size)
        x, y = randomizer.randint(0, width - w), randomizer.randint(0, height - h)
        background.paste(object_image.resize((w, h)), (x, y), mask.resize((w, h)))
        result.append((name, background, [(x / width, y / height, (x+w) / width, (y+h) / height)]))
    return result


def load_triangle_split(randomizer):
    originals = load_triangle_samples()
    randomizer.shuffle(originals)
    cutoff = round(len(originals) * 0.8)
    backgrounds = []
    with ZipFile(TIRE_ARCHIVE) as archive:
        names = sorted(name for name in archive.namelist() if name.lower().endswith((".jpg", ".jpeg", ".png")))
        for name in randomizer.sample(names, 35):
            with Image.open(io.BytesIO(archive.read(name))) as source:
                background = source.convert("RGB")
            background.thumbnail((256, 256))
            backgrounds.append(background)
    return (composite(originals[:cutoff], backgrounds[:25], randomizer),
            composite(originals[cutoff:], backgrounds[25:], randomizer))


def fit(positives, negatives):
    x = np.stack(positives + negatives)
    y = np.r_[np.ones(len(positives)), np.zeros(len(negatives))].astype(np.float32)
    center, scale = x.mean(0), x.std(0) + 0.05
    x = (x - center) / scale
    weights = np.zeros(x.shape[1], dtype=np.float32)
    bias = 0.0
    sample_weight = np.where(y == 1, 0.5 / len(positives), 0.5 / len(negatives))
    for _ in range(210):
        probability = 1 / (1 + np.exp(-np.clip(x @ weights + bias, -40, 40)))
        error = ((probability - y) * sample_weight).astype(np.float32)
        weights -= 0.02 * (x.T @ error + 0.07 * weights)
        bias -= 0.02 * float(error.sum())
    weights = weights / scale
    return weights, bias - float(center @ weights)


def train(kind):
    randomizer = random.Random(42)
    if kind == "triangle":
        training, testing = load_triangle_split(randomizer)
    else:
        directory = ROOT / "data" / "extinguisher"
        images = sorted(path for path in directory.glob("*.jpg")
                        if (directory / "labels" / f"{path.stem}.txt").is_file())
        randomizer.shuffle(images)
        cutoff = round(len(images) * 0.8)
        records = [(path.name, *load_image(path)) for path in images]
        training, testing = records[:cutoff], records[cutoff:]
    positives, negatives, hard_candidates = [], [], []
    for _, image, boxes in training:
        width, height = image.size
        truth = [(x1 * width, y1 * height, x2 * width, y2 * height)
                 for x1, y1, x2, y2 in boxes]
        proposals = list(candidates(image, kind))
        for box in truth:
            positives.append(vector(image.crop(box)))
            nearby = [candidate for candidate in proposals if overlap(candidate, box) >= 0.65]
            positives.extend(vector(image.crop(candidate)) for candidate in
                             randomizer.sample(nearby, min(6, len(nearby))))
        background = [box for box in proposals if all(overlap(box, item) < 0.03 for item in truth)]
        selected = randomizer.sample(background, min(300, len(background)))
        if selected:
            vectors = np.stack([vector(image.crop(box)) for box in selected])
            negatives.extend(vectors[:36])
            hard_candidates.append(vectors[36:])

    if not positives or not negatives or not testing:
        raise ValueError("Training requires annotated images, background crops and test images.")
    weights, bias = fit(positives, negatives)
    for patches in hard_candidates:
        rank = np.argsort(patches @ weights)[-32:]
        negatives.extend(patches[rank])
    weights, bias = fit(positives, negatives)
    target = MODEL_PATH.with_name(f"{kind}.npz")
    results = []
    sample_image, best_iou = None, -1
    for name, image, truth in testing:
        predicted, score = locate(image.copy(), (weights, bias), kind)
        iou = max(overlap(predicted, box) for box in truth) if predicted else 0.0
        results.append({"image": name, "iou": iou, "score": score})
        if iou > best_iou:
            sample_image, best_iou = image, iou
    metrics = {
        "training_images": len(training),
        "test_images": len(testing),
        "training_files": [name for name, _, _ in training],
        "composited_backgrounds": kind == "triangle",
        "localized_at_iou_50": sum(item["iou"] >= 0.5 for item in results),
        "localized_at_iou_50_and_score_80": sum(
            item["iou"] >= 0.5 and item["score"] >= 0.8 for item in results
        ),
        "test_on_vehicle_images": False,
        "test_on_negative_images": False,
        "results": results,
    }
    np.savez(target, weights=weights, bias=bias)
    sample_image.save(target.with_name(f"{kind}_sample.jpg"), quality=95)
    (target.parent / f"{kind}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("extinguisher", "triangle"), nargs="?", default="extinguisher")
    train(parser.parse_args().kind)
