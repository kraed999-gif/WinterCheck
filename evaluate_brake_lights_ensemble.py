"""Combine three brake-state models with validation-only score calibration."""
import argparse
import csv
from functools import cache
from pathlib import Path

from PIL import Image, ImageOps
import json

import numpy as np

from brake_light_detection import DATA, ROOT, STATES, evaluate, features, prepare, scores, vehicle_crop
from train_brake_lights_cnn import load_classifier, logits, torch, yolo_class
from train_brake_lights_combined import aalto_images
from train_brake_lights_localized import light_features

MODEL = ROOT / "model"
RUN = MODEL / "brake_lights_ensemble"
COLOR = MODEL / "brake_lights_combined" / "brake_lights.npz"
LOCAL = MODEL / "brake_lights_localized" / "brake_lights.npz"
CNN = MODEL / "brake_lights_cnn" / "best.pt"


def score_channels(images):
    columns = []
    for path, extractor in ((COLOR, features), (LOCAL, light_features)):
        x = np.stack([extractor(image) for image in images])
        with np.load(path, allow_pickle=False) as fitted:
            raw = scores(x, [fitted[f"arr_{i}"] for i in range(5)])
            columns.append(raw - float(fitted["threshold"]))
    cnn, threshold = load_classifier(CNN)
    inputs = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    columns.append(logits(cnn, inputs) - threshold)
    return np.stack(columns, axis=1)


def main():
    with (DATA / "manifest_expanded.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] != "train"]
    with (DATA / "manifest_expanded.csv").open(newline="", encoding="utf-8") as file:
        used = {row["pixel_sha256"] for row in csv.DictReader(file)}
    with (DATA / "manifest_fresh_test.csv").open(newline="", encoding="utf-8") as file:
        rows.extend(dict(row, split="fresh") for row in csv.DictReader(file)
                    if row["pixel_sha256"] not in used)
    images, found = prepare(rows)
    external = [(row, image) for row, image in aalto_images() if row["split"] in ("test", "march_extra")]
    images = np.concatenate((images, np.stack([image for _, image in external])))
    found = np.r_[found, np.ones(len(external), dtype=bool)]
    rows.extend(dict(row, split="aalto_" + row["split"]) for row, _ in external)
    actual = np.array([STATES.index(row["state"]) for row in rows])
    split = np.array([row["split"] for row in rows])
    val = (split == "val") & found
    raw = score_channels(images)
    scale = raw[val].std(axis=0).clip(min=1e-3)
    # Equal contribution from each model. Use only the validation set to set the ensemble threshold.
    score = (raw / scale).mean(axis=1)
    threshold = max(np.linspace(-1, 1, 41),
                    key=lambda t: (evaluate(actual[val], score[val] >= t)["balanced_accuracy"], -abs(t)))
    predicted = np.where(found, score >= threshold, -1)
    RUN.mkdir(parents=True, exist_ok=True)
    report = {"settings": {"scale": scale.tolist(), "threshold": float(threshold)},
              "metrics": {name: evaluate(actual[split == name], predicted[split == name])
                          for name in ("val", "test", "fresh", "aalto_test", "aalto_march_extra")}}
    march = np.isin(split, ("aalto_test", "aalto_march_extra"))
    report["metrics"]["aalto_march_combined"] = evaluate(actual[march], predicted[march])
    (RUN / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (RUN / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "split", "actual", "predicted"))
        for row, label in zip(rows, predicted):
            writer.writerow((row["image"], row["split"], row["state"], STATES[label] if label >= 0 else "abstain"))
    print(json.dumps(report, indent=2), flush=True)


@cache
def settings_for_inference():
    return json.loads((RUN / "evaluation.json").read_text(encoding="utf-8"))["settings"]


@cache
def vehicle_detector():
    return yolo_class(str(MODEL / "plate_run" / "yolo11n.pt"))


def classify(photo, supplied_crop=False):
    settings = settings_for_inference()
    bounds = None
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if supplied_crop:
        crop = image.resize((96, 64), Image.Resampling.BILINEAR)
    else:
        image.thumbnail((480, 480), Image.Resampling.LANCZOS)
        detector = vehicle_detector()
        detection = detector.predict(image, classes=[2, 5, 7], imgsz=640, conf=0.20, verbose=False)[0]
        crop, bounds = vehicle_crop(detection, image)
    state = "abstain"
    if crop is not None:
        score = (score_channels(np.array(crop)[None]) / settings["scale"]).mean()
        state = STATES[int(score >= settings["threshold"])]
    if bounds is not None:
        bounds = [coordinate / (image.width if index % 2 == 0 else image.height)
                  for index, coordinate in enumerate(bounds)]
    return state, bounds


def predict(photo, supplied_crop):
    state, _ = classify(photo, supplied_crop)
    print(json.dumps({"state": state}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--crop", action="store_true", help="The image is already cropped to one vehicle rear.")
    args = parser.parse_args()
    if args.image:
        predict(args.image, args.crop)
    else:
        main()

