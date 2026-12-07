"""Train a compact brake-light classifier on labelled vehicle crops."""

import argparse
import csv
import json
from pathlib import Path
from PIL import Image, ImageOps

import numpy as np

from brake_light_detection import DATA, ROOT, STATES, evaluate, prepare, vehicle_crop
from train_brake_lights_combined import aalto_images
from plate_detection import load_yolo

yolo_class = load_yolo()
import torch
from torch import nn
from torch.nn import functional as F


class BrakeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.BatchNorm2d(40), nn.SiLU(),
            nn.Conv2d(40, 48, 3, padding=1), nn.BatchNorm2d(48), nn.SiLU(),
        )
        self.output = nn.Sequential(nn.Linear(48 * 12 * 2, 80), nn.SiLU(),
                                    nn.Dropout(0.28), nn.Linear(80, 1))

    def forward(self, rgb):
        red, green, blue = rgb.unbind(dim=1)
        warm = (red - torch.maximum(green, blue)).clamp(min=0)
        x = self.conv(torch.cat((rgb, warm[:, None]), dim=1))
        x = torch.cat((F.adaptive_avg_pool2d(x, (3, 4)), F.adaptive_max_pool2d(x, (3, 4))), dim=1)
        return self.output(x.flatten(1)).squeeze(1)


def augment(images, generator):
    count = len(images)
    random = torch.rand((count, 6), generator=generator)
    shift = torch.zeros((count, 2, 3))
    shift[:, 0, 0] = (0.85 + 0.30 * random[:, 0]) * torch.where(random[:, 1] < 0.5, -1, 1)
    shift[:, 1, 1] = 0.85 + 0.30 * random[:, 0]
    shift[:, 0, 2] = 0.16 * (random[:, 2] - 0.5)
    shift[:, 1, 2] = 0.14 * (random[:, 3] - 0.5)
    grid = F.affine_grid(shift, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    gain = (0.78 + 0.44 * random[:, 4])[:, None, None, None]
    gamma = (0.82 + 0.36 * random[:, 5])[:, None, None, None]
    return (images.pow(gamma) * gain).clamp(0, 1)


def logits(model, data):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in data.split(64)]).numpy()


def run(manifest, epochs, output):
    output.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as file:
        primary = list(csv.DictReader(file))
    crops, found = prepare(primary)
    external = aalto_images()
    rows = [dict(row, source="Harvard") for row in primary] + [row for row, _ in external]
    x = torch.from_numpy(np.concatenate((crops, np.stack([arr for _, arr in external])))).permute(0, 3, 1, 2).float() / 255
    y = np.array([STATES.index(row["state"]) for row in rows])
    groups = np.array([row["split"] if row["source"] == "Harvard" else "aalto_" + row["split"] for row in rows])
    available = np.r_[found, np.ones(len(external), dtype=bool)]
    val = groups == "val"
    labels = torch.from_numpy(y).float()
    train = available & np.isin(groups, ("train", "aalto_train"))
    # Balance the state labels inside each training source and sample both sources each epoch.
    weights = np.zeros(len(y))
    for group, portion in (("train", 0.8), ("aalto_train", 0.2)):
        for state in (0, 1):
            mask = (groups == group) & train & (y == state)
            weights[mask] = portion / (2 * np.count_nonzero(mask))
    torch.manual_seed(148)
    generator = torch.Generator().manual_seed(148)
    model = BrakeClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00017)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.multinomial(torch.from_numpy(weights), int(train.sum()), replacement=True, generator=generator)
        for batch in indices.split(48):
            if len(batch) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(augment(x[batch], generator)), labels[batch])
            loss.backward()
            optimizer.step()
        scheduler.step()
        val_logits = logits(model, x[val])
        auc = np.mean(val_logits[y[val] == 1][:, None] > val_logits[y[val] == 0])
        for limit in np.arange(-1.5, 1.6, 0.25):
            pred = np.where(available[val], val_logits >= limit, -1)
            quality = evaluate(y[val], pred)["balanced_accuracy"]
            rank = (auc + quality) / 2, -abs(limit)
            if best is None or rank > best:
                best = rank
                threshold = float(limit)
                torch.save({"state_dict": model.state_dict(), "threshold": threshold, "epoch": epoch},
                           output / "best.pt")
        history.append({"epoch": epoch, "validation_auc": float(auc)})
        if epoch == 1 or epoch % 3 == 0:
            print(f"epoch {epoch}/{epochs}, validation AUC {auc:.3f}", flush=True)
    saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    predicted = np.where(available, logits(model, x) >= saved["threshold"], -1)
    report = {
        "train": {"harvard": int(np.sum((groups == "train") & train)),
                  "aalto": int(np.sum((groups == "aalto_train") & train))},
        "selected_epoch": saved["epoch"],
        "threshold": saved["threshold"],
        "history": history,
        "metrics": {group: evaluate(y[groups == group], predicted[groups == group])
                    for group in ("val", "test", "aalto_test", "aalto_march_extra")},
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "split", "recording", "image", "actual", "predicted"))
        for row, prediction in zip(rows, predicted):
            writer.writerow((row["source"], row["split"], row["recording"], row["image"], row["state"],
                             STATES[prediction] if prediction >= 0 else "abstain"))
    print(json.dumps(report["metrics"], indent=2), flush=True)


def load_classifier(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BrakeClassifier()
    model.load_state_dict(saved["state_dict"])
    return model, saved["threshold"]


def evaluate_fresh(checkpoint, output):
    model, threshold = load_classifier(checkpoint)
    used = set()
    for name in ("manifest_expanded.csv", "manifest.csv"):
        with (DATA / name).open(newline="", encoding="utf-8") as file:
            used.update(row["pixel_sha256"] for row in csv.DictReader(file))
    with (DATA / "manifest_fresh_test.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["pixel_sha256"] not in used]
    images, found = prepare(rows)
    pixels = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    y = np.array([STATES.index(row["state"]) for row in rows])
    pred = np.where(found, logits(model, pixels) >= threshold, -1)
    report = evaluate(y, pred)
    report["note"] = "New frame files from the same held-out folder groups, not independently recorded."
    (output / "fresh_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "fresh_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("recording", "image", "actual", "predicted"))
        for row, state in zip(rows, pred):
            writer.writerow((row["recording"], row["image"], row["state"], STATES[state] if state >= 0 else "abstain"))
    print(json.dumps(report, indent=2), flush=True)


def predict_photo(checkpoint, photo):
    model, threshold = load_classifier(checkpoint)
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((480, 480), Image.Resampling.LANCZOS)
    detector = yolo_class(str(ROOT / "model" / "plate_run" / "yolo11n.pt"))
    detection = detector.predict(image, classes=[2, 5, 7], imgsz=640, conf=0.20, verbose=False)[0]
    crop, bounds = vehicle_crop(detection, image)
    state = "abstain"
    if crop is not None:
        pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1)[None].float() / 255
        state = STATES[int(logits(model, pixels)[0] >= threshold)]
    print(json.dumps({"state": state, "vehicle_bounds_on_resized_image": bounds}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest_expanded.csv")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--output", type=Path, default=ROOT / "model" / "brake_lights_cnn")
    parser.add_argument("--fresh-test", action="store_true")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    checkpoint = args.output / "best.pt"
    if args.image:
        predict_photo(checkpoint, args.image)
    elif args.fresh_test:
        evaluate_fresh(checkpoint, args.output)
    else:
        run(args.manifest, args.epochs, args.output)

