"""Train on Harvard vehicle crops and Aalto's February session; hold out March."""

import argparse
import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from brake_light_detection import DATA, ROOT, SIZE, STATES, evaluate, features, fit, prepare, scores

RUN = ROOT / "model" / "brake_lights_combined"
ARCHIVE = DATA / "aalto_source.zip"


def aalto_images():
    records = {}
    with ZipFile(ARCHIVE) as file:
        for name in sorted(file.namelist()):
            entry = PurePosixPath(name)
            matched = re.fullmatch(r"testdrive(\d+\.\d+)\.png", entry.name)
            if not matched or len(entry.parts) != 3:
                continue
            date = datetime.fromtimestamp(float(matched[1]), timezone.utc).date().isoformat()
            state = {"ON": "on", "OFF": "off"}[entry.parent.name.split("_")[1]]
            with Image.open(io.BytesIO(file.read(name))) as source:
                rgb = source.convert("RGB")
                key = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                # Official TEST remains the primary benchmark. March TRAIN is never fitted.
                if date == "2020-02-05" and entry.parts[0] == "TRAIN":
                    split = "train"
                elif date == "2020-03-02":
                    split = "test" if entry.parts[0] == "TEST" else "march_extra"
                else:
                    raise ValueError(f"Unexpected recording date {date}")
                row = dict(source="Aalto", image=name, state=state, recording=date, split=split, pixel_sha256=key)
                if key in records and records[key][0]["state"] != state:
                    raise ValueError("Conflicting labels for an identical Aalto image")
                if key not in records or split == "test":
                    records[key] = (row, np.asarray(rgb.resize(SIZE, Image.Resampling.BILINEAR)))
    return list(records.values())


def train(manifest, output):
    with manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    crops, found = prepare(rows)
    harvard = [(dict(source="Harvard", **row), image) for row, image in zip(rows, crops)]
    aalto = aalto_images()
    records, images = zip(*(harvard + aalto))
    available = np.concatenate((found, np.ones(len(aalto), dtype=bool)))
    source = np.array([row["source"] for row in records])
    split = np.array([row["split"] for row in records])
    group = np.array([row["recording"].split("_")[0] for row in records])
    y = np.array([STATES.index(row["state"]) for row in records])
    x = np.stack([features(image) for image in images])

    masks = {
        "train": (split == "train") & available,
        "harvard_cloudy_validation": split == "val",
        "harvard_day_night_test_previously_evaluated": (source == "Harvard") & (split == "test"),
        "aalto_official_test": (source == "Aalto") & (split == "test"),
        "aalto_march_additional": split == "march_extra",
    }
    train_mask = masks["train"]
    val_mask = masks["harvard_cloudy_validation"]
    harvard_folds = [(train_mask & (group != name), train_mask & (group == name))
                     for name in ("Day", "Night", "Rainy")]
    # Use only Harvard validation and the Harvard training-group folds to select parameters.
    best = None
    for kernel in (0, 0.5, 1, 2):
        for regularization in (0.15, 0.6, 2):
            fitted = fit(x[train_mask], y[train_mask], regularization, kernel)
            val_scores = scores(x[val_mask], fitted)
            folds = [(scores(x[held], fit(x[keep], y[keep], regularization, kernel)), y[held])
                     for keep, held in harvard_folds]
            for threshold in (-0.125, 0, 0.125):
                pred = np.where(available[val_mask], val_scores >= threshold, -1)
                val_accuracy = evaluate(y[val_mask], pred)["balanced_accuracy"]
                fold_accuracy = np.mean([evaluate(actual, score >= threshold)["balanced_accuracy"]
                                         for score, actual in folds])
                rank = (val_accuracy + fold_accuracy) / 2, -abs(threshold)
                if best is None or rank > best[0]:
                    best = rank, kernel, regularization, threshold, fitted

    _, kernel, regularization, threshold, fitted = best
    prediction = np.where(available, scores(x, fitted) >= threshold, -1)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "brake_lights.npz", *fitted, threshold=threshold)
    report = {
        "scope": "classifies the selected vehicle crop as brake light on/off",
        "method": "regularized spatial color classifier",
        "model_selection": {"kernel_scale": kernel, "regularization": regularization, "threshold": threshold},
        "training_counts": {name: int(np.sum(train_mask & (source == name))) for name in ("Harvard", "Aalto")},
        "metrics": {name: evaluate(y[mask], prediction[mask]) for name, mask in masks.items()},
        "limitations": ["Aalto test uses supplied vehicle crops and is conditional on crop availability.",
                        "Aalto held-out clips share a recording date, so image count is not an independent sample count.",
                        "Harvard held-out groups have already been evaluated for a prior run."],
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["source", "image", "state", "recording", "split", "pixel_sha256", "predicted"])
        writer.writeheader()
        for row, result in zip(records, prediction):
            values = {key: row[key] for key in writer.fieldnames[:-1]}
            writer.writerow(dict(**values, predicted=STATES[result] if result >= 0 else "abstain"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.csv")
    parser.add_argument("--output", type=Path, default=RUN)
    args = parser.parse_args()
    train(args.manifest, args.output)

