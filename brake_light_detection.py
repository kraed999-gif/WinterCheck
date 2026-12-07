import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from plate_detection import load_yolo

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "brake_lights"
RUN = ROOT / "model" / "brake_lights_run_v2"
SIZE = (96, 64)
STATES = ("off", "on")


def vehicle_crop(result, image):
    coordinates = result.boxes.xyxy.cpu().numpy()
    width, height = image.size
    candidates = []
    for x1, y1, x2, y2 in coordinates:
        center = (x1 + x2) / (2 * width)
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width > 0.90 * width or box_width > 3.4 * box_height:
            continue
        if abs(center - 0.5) > 0.23 or y2 < height * 0.36 or y2 < y1 + 12 or x2 < x1 + 14:
            continue
        score = (y2 / height) + 0.2 * (x2 - x1) / width - 2.0 * abs(center - 0.5)
        candidates.append((score, (int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)))))
    if candidates:
        bounds = max(candidates)[1]
        return image.crop(bounds).resize(SIZE, Image.Resampling.BILINEAR), bounds
    return None, None


def prepare(rows):
    RUN.mkdir(parents=True, exist_ok=True)
    crop_folder = DATA / "vehicle_crops_v2"
    crop_folder.mkdir(exist_ok=True)
    pending = [row for row in rows if not (crop_folder / (Path(row["image"]).stem + ".json")).exists()]
    if pending:
        model = load_yolo()(str(ROOT / "model" / "plate_run" / "yolo11n.pt"))
        for start in range(0, len(pending), 12):
            batch = pending[start:start + 12]
            images = [Image.open(DATA / row["image"]).convert("RGB") for row in batch]
            results = model.predict(images, classes=[2, 5, 7], imgsz=640, conf=0.20, verbose=False)
            for row, image, result in zip(batch, images, results):
                name = Path(row["image"]).stem
                crop, bounds = vehicle_crop(result, image)
                if crop is not None:
                    crop.save(crop_folder / (name + ".png"))
                (crop_folder / (name + ".json")).write_text(json.dumps(bounds), encoding="utf-8")
            if start % 120 == 0:
                print(f"Vehicle crops {start + len(batch)}/{len(pending)}", flush=True)
    arrays = []
    available = []
    for row in rows:
        path = crop_folder / (Path(row["image"]).stem + ".png")
        available.append(path.exists())
        arrays.append(np.asarray(Image.open(path)) if path.exists() else np.zeros((64, 96, 3), dtype=np.uint8))
    return np.asarray(arrays), np.array(available)


def region_features(region):
    red, green, blue = region.reshape(-1, 3).T
    excess = red - np.maximum(green, blue)
    levels = [
        red, green, blue, excess, excess / (red + 0.10),
        np.minimum(green, blue) * np.maximum(excess, 0),
    ]
    summaries = [np.quantile(level, [0.50, 0.85, 0.96, 0.995]) for level in levels]
    ratios = [
        np.mean((red > level) & (excess > delta))
        for level in (0.35, 0.65, 0.85)
        for delta in (0.10, 0.22, 0.38)
    ]
    value = np.maximum.reduce((red, green, blue))
    chroma = value - np.minimum.reduce((red, green, blue))
    saturation = chroma / np.maximum(value, 0.001)
    is_warm = (red == value) & (green >= blue - 0.20)
    warm_statistics = []
    for minimum_saturation in (0.35, 0.51, 0.65):
        for minimum_value in (0.65, 0.80, 0.86, 0.94):
            mask = is_warm & (saturation >= minimum_saturation) & (value >= minimum_value)
            warm_statistics.extend((np.mean(mask), np.mean(value * mask), np.mean(saturation * mask)))
    return np.concatenate([*summaries, ratios, warm_statistics])


def features(image):
    image = np.asarray(image, dtype=np.float64) / 255.0
    left = image[:, :48]
    right = image[:, 48:][:, ::-1]
    parts = [region_features(image)]
    for top, bottom in ((0, 24), (16, 40), (32, 56), (48, 64), (0, 64)):
        for edge in (24, 48):
            sides = [region_features(side[top:bottom, :edge]) for side in (left, right)]
            parts.extend((np.minimum(*sides), np.maximum(*sides)))
    for top, bottom in ((0, 22), (22, 43), (43, 64)):
        parts.append(region_features(image[top:bottom, 27:69]))
    return np.concatenate(parts)


def fit(x, y, regularization, kernel_scale):
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.008)
    train = np.clip((x - mean) / scale, -5, 5)
    kernel = similarity(train, train, kernel_scale)
    target = 2 * y - 1
    sample = np.where(y == 1, y.mean(), 1 - y.mean()) * 2
    coef = np.linalg.solve(kernel + np.diag(regularization * sample), target)
    return mean, scale, train, coef, np.array(kernel_scale)


def similarity(a, b, kernel_scale):
    dots = a @ b.T / a.shape[1]
    if kernel_scale == 0:
        return dots + 1
    distance = (a ** 2).mean(1)[:, None] + (b ** 2).mean(1)[None, :] - 2 * dots
    return np.exp(-np.maximum(distance, 0) / kernel_scale)


def scores(x, model):
    mean, scale, train, coef, kernel_scale = model
    return similarity(np.clip((x - mean) / scale, -5, 5), train, kernel_scale) @ coef


def evaluate(actual, predicted):
    matrix = [[int(np.sum((actual == i) & (predicted == j))) for j in (0, 1, -1)] for i in (0, 1)]
    recalls = [row[i] / sum(row) if sum(row) else None for i, row in enumerate(matrix)]
    return {
        "images": len(actual),
        "classified": int(np.sum(predicted != -1)),
        "accuracy": float(np.mean(predicted == actual)),
        "balanced_accuracy": float(np.mean(recalls)) if None not in recalls else None,
        "recall_off": recalls[0],
        "recall_on": recalls[1],
        "confusion_off_on_abstain": matrix,
    }


def train():
    with (DATA / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    images, available = prepare(rows)
    x = np.zeros((len(rows), len(features(images[0]))))
    x[available] = np.stack([features(image) for image in images[available]])
    y = np.array([STATES.index(row["state"]) for row in rows])
    groups = np.array([row["recording"].split("_")[0] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train_rows = (splits == "train") & available
    validation = splits == "val"
    best = None
    for kernel in (0, 0.5, 1, 2, 4):
        for reg in (0.03, 0.15, 0.6, 2.0):
            model = fit(x[train_rows], y[train_rows], reg, kernel)
            validation_scores = scores(x[validation], model)
            fold_scores = []
            for group in np.unique(groups[train_rows]):
                included = train_rows & (groups != group)
                held = train_rows & (groups == group)
                fold_model = fit(x[included], y[included], reg, kernel)
                fold_scores.append((scores(x[held], fold_model), y[held]))
            for threshold in (-0.25, -0.125, 0, 0.125, 0.25):
                pred = np.where(available[validation], (validation_scores >= threshold).astype(int), -1)
                val_metric = evaluate(y[validation], pred)["balanced_accuracy"]
                folds = [evaluate(actual, (score >= threshold).astype(int))["balanced_accuracy"]
                         for score, actual in fold_scores]
                rank = (np.mean(folds) + val_metric) / 2, min(folds + [val_metric]), -abs(threshold)
                if best is None or rank > best[0]:
                    best = rank, kernel, reg, threshold, model, folds
    _, kernel, reg, threshold, model, folds = best
    prediction = np.where(available, (scores(x, model) >= threshold).astype(int), -1)
    np.savez_compressed(RUN / "brake_lights.npz", *model, threshold=threshold)
    report = {
        "dataset": "doi:10.7910/DVN/GXFRCQ",
        "scope": "brake light on/off for the selected front vehicle",
        "method": "COCO YOLO11n vehicle crop and regularized spatial color classifier",
        "model_selection": {"kernel_scale": kernel, "regularization": reg, "threshold": threshold,
                            "training_group_balanced_accuracy": dict(zip(np.unique(groups[train_rows]), folds))},
        "splits": {split: evaluate(y[splits == split], prediction[splits == split]) for split in ("train", "val", "test")},
        "test_by_condition": {},
    }
    test = splits == "test"
    report["test_classified_only"] = evaluate(y[test & available], prediction[test & available])
    for group in np.unique(groups[test]):
        mask = test & (groups == group)
        report["test_by_condition"][group] = evaluate(y[mask], prediction[mask])
    (RUN / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (RUN / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "recording", "split", "actual", "predicted"])
        for row, result in zip(rows, prediction):
            writer.writerow([row["image"], row["recording"], row["split"], row["state"],
                             STATES[result] if result >= 0 else "abstain"])
    print(json.dumps(report, indent=2), flush=True)


def predict(path, weights):
    with np.load(weights, allow_pickle=False) as checkpoint:
        model = [checkpoint[f"arr_{index}"] for index in range(5)]
        threshold = float(checkpoint["threshold"])
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    original_width, original_height = image.size
    image.thumbnail((480, 480), Image.Resampling.LANCZOS)
    model_yolo = load_yolo()(str(ROOT / "model" / "plate_run" / "yolo11n.pt"))
    result = model_yolo.predict(image, classes=[2, 5, 7], imgsz=640, conf=0.20, verbose=False)[0]
    crop, bounds = vehicle_crop(result, image)
    state = "abstain"
    if crop is not None:
        state = STATES[int(scores(features(crop)[None], model)[0] >= threshold)]
    if bounds is not None:
        x1, y1, x2, y2 = bounds
        bounds = [round(x1 * original_width / image.width), round(y1 * original_height / image.height),
                  round(x2 * original_width / image.width), round(y2 * original_height / image.height)]
    print(json.dumps({"state": state, "vehicle_bounds_xyxy": bounds}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "brake_lights.npz")
    args = parser.parse_args()
    if args.image:
        predict(args.image, args.checkpoint)
    else:
        train()

