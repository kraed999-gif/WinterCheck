"""Evaluate a brake-light classifier with localized, symmetric emission features."""
import csv
import json

import numpy as np

from brake_light_detection import DATA, ROOT, STATES, evaluate, fit, prepare, scores
from train_brake_lights_combined import aalto_images

RUN = ROOT / "model" / "brake_lights_localized"


def peak_maps(image):
    r, g, b = (image.astype(np.float32) / 255).transpose(2, 0, 1)
    red_excess = np.maximum(r - np.maximum(g, b), 0)
    saturation = (r - np.minimum(g, b)) / np.maximum(r, 0.01)
    # Bright saturated red and bright, less saturated emitters with a red halo.
    emission = r * red_excess
    highlight = r * np.clip(saturation, 0, 1) * (r > 0.72)
    local = sum(np.roll(np.roll(emission, dy, 0), dx, 1)
                for dx, dy in ((0, -4), (0, 4), (-4, 0), (4, 0))) / 4
    contrast = np.maximum(emission - local, 0)
    return emission, highlight, contrast, r


def light_features(image):
    output = []
    for intensity in peak_maps(image):
        for border in (0, 6):
            for a, b in ((7, 29), (18, 47), (29, 58), (8, 58)):
                left = intensity[a:b, border:32]
                right = intensity[a:b, 64:96-border]
                lh = np.quantile(left, [0.85, 0.95, 0.99, 0.999], axis=1)
                rh = np.quantile(right, [0.85, 0.95, 0.99, 0.999], axis=1)
                nearby = np.maximum.reduce([np.roll(rh, shift, axis=0) for shift in (-2, -1, 0, 1, 2)])
                paired = np.sqrt(lh * nearby)
                output.extend(np.quantile(paired, [0.5, 0.85, 1], axis=0).ravel())
                output.extend(np.minimum(lh.max(0), rh.max(0)))
                output.extend(np.maximum(lh.max(0), rh.max(0)))
        for a, b in ((4, 18), (15, 30), (26, 43)):
            output.extend(np.quantile(intensity[a:b, 35:61], [0.8, 0.95, 0.99, 0.999]))
    return np.asarray(output)


def main():
    def read(name):
        with (DATA / name).open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))
    rows = read("manifest_expanded.csv")
    used = {row["pixel_sha256"] for row in rows}
    rows += [dict(row, split="fresh") for row in read("manifest_fresh_test.csv")
             if row["pixel_sha256"] not in used]
    images, found = prepare(rows)
    aalto = aalto_images()
    records = [dict(row, source="Harvard") for row in rows] + [row for row, _ in aalto]
    found = np.r_[found, np.ones(len(aalto), dtype=bool)]
    x = np.stack([light_features(image) for image in images] +
                 [light_features(image) for _, image in aalto])
    y = np.array([STATES.index(row["state"]) for row in records])
    split = np.array([row["split"] if row["source"] == "Harvard" else "aalto_" + row["split"]
                      for row in records])
    condition = np.array([row["recording"].split("_")[0] for row in records])
    masks = {name: split == name for name in ("train", "val", "test", "fresh", "aalto_test", "aalto_march_extra")}
    validation = masks["val"] & found
    best = None
    for include_aalto in (False, True):
        train = found & (masks["train"] | (include_aalto & (split == "aalto_train")))
        folds = [(train & (condition != name), train & (condition == name))
                 for name in ("Day", "Night", "Rainy")]
        for kernel in (0, 0.75, 2.0):
            for regularization in (0.08, 0.5, 2.5):
                model = fit(x[train], y[train], regularization, kernel)
                validation_scores = scores(x[validation], model)
                fold_scores = [(scores(x[held], fit(x[rest], y[rest], regularization, kernel)), y[held])
                               for rest, held in folds]
                for threshold in (-0.20, -0.10, 0, 0.10, 0.20):
                    accuracies = [evaluate(y[validation], validation_scores >= threshold)["balanced_accuracy"]]
                    accuracies.extend(evaluate(actual, values >= threshold)["balanced_accuracy"]
                                      for values, actual in fold_scores)
                    rank = np.mean(accuracies), min(accuracies), -abs(threshold)
                    if best is None or rank > best[0]:
                        best = rank, model, threshold, include_aalto, regularization, accuracies
    _, model, threshold, include_aalto, reg, validation = best
    pred = np.where(found, scores(x, model) >= threshold, -1)
    RUN.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN / "brake_lights.npz", *model, threshold=threshold)
    report = {"model_selection": {"include_aalto": include_aalto, "kernel": float(model[-1]), "regularization": reg,
                                  "threshold": threshold, "validation_cloudy_day_night_rainy": validation},
              "metrics": {name: evaluate(y[mask], pred[mask]) for name, mask in masks.items()},
              "road_by_condition": {name: evaluate(y[mask], pred[mask]) for name in ("Day", "Night")
                                    if (mask := (condition == name) & masks["test"]).any()}}
    (RUN / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (RUN / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "recording", "split", "image", "actual", "predicted"))
        for row, state in zip(records, pred):
            writer.writerow((row["source"], row["recording"], row["split"], row["image"], row["state"],
                             STATES[state] if state >= 0 else "abstain"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

