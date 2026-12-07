"""Prepare background samples, train, and evaluate the local extinguisher detector."""
import argparse
import csv
from functools import cache
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

from PIL import Image, ImageOps

from organize_inspection_data import DEST, EXTENSIONS, SOURCES, read_image, visual_hash
from plate_detection import RUN as PLATE_RUN, detection_result, load_yolo
from train import ROOT, TIRE_ARCHIVE

DATA = DEST / "fire_extinguisher"
CONFIG = DATA / "detection.yaml"
RUN = ROOT / "model" / "extinguisher_run"
CHECKPOINT = RUN / "training" / "weights" / "best.pt"
METRICS = RUN / "held_out_metrics.json"
IMAGE_SIZE = 224
# A box occupying most of the frame does not reliably localize a visible object.
MAX_BOX_AREA = 0.80


@cache
def detector():
    return load_yolo()(CHECKPOINT)


def predict_extinguisher(raw):
    with Image.open(raw) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    threshold = decision_threshold()
    boxes = detector().predict(image, imgsz=IMAGE_SIZE, conf=threshold, rect=False,
                               device="cpu", verbose=False)[0].boxes
    return detection_result("extinguisher", boxes, MAX_BOX_AREA)


def combined_boxes(model, image, size, threshold, layout):
    from equipment import overlap

    width, height = image.size
    windows = [(0, 0, width, height)]
    if layout == "vertical":
        windows.extend(((0, 0, round(.64 * width), height),
                        (round(.36 * width), 0, width, height)))
    views = [image.crop(window) for window in windows]
    detections = []
    for (left, top, right, bottom), prediction in zip(windows, model.predict(
            views, imgsz=size, conf=threshold, rect=False, device="cpu", verbose=False), strict=True):
        hits = detection_result("extinguisher", prediction.boxes, MAX_BOX_AREA)["detections"]
        for hit in hits:
            a, b, c, d = hit["bounds"]
            if len(windows) > 1 and (left > 0 and a < .015 or right < width and c > .985):
                continue
            hit["bounds"] = [(left + a*(right-left))/width, (top + b*(bottom-top))/height,
                             (left + c*(right-left))/width, (top + d*(bottom-top))/height]
            detections.append(hit)
    best = []
    for hit in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        if all(overlap(hit["bounds"], item["bounds"]) < .45 for item in best):
            best.append(hit)
    return best


@cache
def combined_detector():
    config = ROOT / "model/extinguisher_combined/settings.json"
    if not config.is_file():
        return None
    settings = json.loads(config.read_text(encoding="utf-8"))
    checkpoint = ROOT / settings["checkpoint"]
    if not checkpoint.is_file():
        return None
    return load_yolo()(checkpoint), settings


def predict_combined_extinguisher(raw):
    configured = combined_detector()
    if configured is None:
        return predict_extinguisher(raw)
    model, settings = configured
    with Image.open(raw) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    hits = combined_boxes(model, image, settings["image_size"], settings["threshold"], settings["layout"])
    return {"detections": hits}


def strongest_localized_box(boxes, max_box_area=MAX_BOX_AREA):
    candidates = []
    for score, bounds in zip(boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True):
        left, top, right, bottom = bounds
        if (right - left) * (bottom - top) <= max_box_area:
            candidates.append((score, bounds))
    return max(candidates, key=lambda item: item[0], default=(0.0, None))


@cache
def decision_threshold():
    return json.loads(METRICS.read_text(encoding="utf-8"))["threshold"]


def safety_group(name):
    stem = Path(name).stem.split(".rf.", 1)[0]
    return re.sub(r"(?:_1)?_jpg$", "", stem).lower()


def prepare_backgrounds():
    output = DATA / "background"
    manifest = output / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if not (output / row["image"]).is_file() or (output / row["label"]).stat().st_size:
                    raise ValueError(f"Incomplete background data: {row['image']}")
        return

    randomizer = random.Random(42)
    rows = []
    fingerprints = []
    exact = set()
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)

    collections = [
        ("firesafetynet", SOURCES / "FireSafetyNet-detection.zip", (100, 25, 30)),
        ("tires", TIRE_ARCHIVE, (100, 25, 30)),
    ]
    for source, path, limits in collections:
        with ZipFile(path) as archive:
            names = sorted(name for name in archive.namelist()
                           if Path(name).suffix.lower() in EXTENSIONS
                           and (source == "tires" or "/images/" in name))
            if source == "firesafetynet":
                labels = {name: archive.read(name.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt")
                          for name in names}
                positive_groups = {safety_group(name) for name, annotation in labels.items()
                                   if any(line.split()[:1] == [b"3"] for line in annotation.splitlines())}
                names = [name for name in names if safety_group(name) not in positive_groups]
            groups = set()
            randomizer.shuffle(names)
            for split, limit in zip(("test", "val", "train"), (limits[2], limits[1], limits[0])):
                accepted = 0
                while names and accepted < limit:
                    name = names.pop()
                    group = safety_group(name) if source == "firesafetynet" else Path(name).stem.lower()
                    if group in groups:
                        continue
                    raw = archive.read(name)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest in exact:
                        continue
                    image = read_image(raw)
                    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    if min(image.size) < 24:
                        continue
                    fingerprint = visual_hash(image)
                    if any((fingerprint ^ previous).bit_count() <= 5 for previous in fingerprints):
                        continue
                    exact.add(digest)
                    fingerprints.append(fingerprint)
                    groups.add(group)
                    filename = f"{source}_{len(rows) + 1:04}"
                    photo = f"images/{split}/{filename}.jpg"
                    label = f"labels/{split}/{filename}.txt"
                    image.save(output / photo, quality=92, optimize=True)
                    (output / label).write_bytes(b"")
                    rows.append({"image": photo, "label": label, "split": split,
                                 "source": source, "source_item": name, "sha256": digest})
                    accepted += 1
                print(f"{source} {split}: {accepted} no-extinguisher images", flush=True)
    if not rows:
        raise ValueError("No usable background images")
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_model(epochs, *, config=CONFIG, run=RUN, image_size=IMAGE_SIZE):
    yolo = load_yolo()
    from ultralytics.models.yolo.detect import DetectionTrainer

    class EquipmentTrainer(DetectionTrainer):
        def read_results_csv(self):
            if not self.csv.is_file():
                return {}
            with self.csv.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            return {name: [float(row[name]) for row in rows] for name in rows[0]}

    yolo(PLATE_RUN / "yolo11n.pt").train(
        trainer=EquipmentTrainer, data=str(config), imgsz=image_size, epochs=epochs, batch=16,
        workers=0, device="cpu", seed=42, freeze=10, optimizer="AdamW", lr0=0.001,
        mosaic=0.15, close_mosaic=1, plots=False, project=str(run), name="training", exist_ok=True,
    )


def top_predictions(model, paths, *, image_size=IMAGE_SIZE, max_box_area=MAX_BOX_AREA):
    for offset in range(0, len(paths), 8):
        batch = paths[offset:offset + 8]
        results = model.predict([str(path) for path in batch], imgsz=image_size,
                                conf=0.05, rect=False, device="cpu", verbose=False)
        for result in results:
            yield strongest_localized_box(result.boxes, max_box_area)


def collect_predictions(model, split, *, data=DATA, image_size=IMAGE_SIZE, max_box_area=MAX_BOX_AREA):
    positive = sorted((data / "images" / split).glob("*.jpg"))
    negative = sorted((data / "background" / "images" / split).glob("*.jpg"))
    paths = positive + negative
    records = []
    from equipment import overlap

    predictions = top_predictions(model, paths, image_size=image_size, max_box_area=max_box_area)
    for index, (path, (score, best)) in enumerate(zip(paths, predictions, strict=True)):
        if best is None:
            records.append((path, 0.0, 0.0))
            continue
        truth = []
        if index < len(positive):
            label = data / "labels" / split / f"{path.stem}.txt"
            for line in label.read_text(encoding="ascii").splitlines():
                _, x, y, width, height = map(float, line.split())
                truth.append((x-width/2, y-height/2, x+width/2, y+height/2))
        iou = max((overlap(best, box) for box in truth), default=0)
        records.append((path, score, iou))
    return records[:len(positive)], records[len(positive):]


def performance(positives, negatives, threshold):
    localized = sum(score >= threshold and iou >= 0.5 for _, score, iou in positives)
    false_alarms = sum(score >= threshold for _, score, _ in negatives)
    return {"positive_images": len(positives), "localized_at_iou_50": localized,
            "negative_images": len(negatives), "false_alarms": false_alarms}


def evaluate():
    model = detector()
    val_pos, val_neg = collect_predictions(model, "val")
    candidates = [i / 100 for i in range(10, 96, 5)] + [0.99]
    stats = [(value, performance(val_pos, val_neg, value)) for value in candidates]
    threshold, val_report = max(
        stats, key=lambda item: (
            item[1]["false_alarms"] <= max(1, int(len(val_neg) * 0.03)),
            item[1]["localized_at_iou_50"], -item[1]["false_alarms"], item[0],
        ),
    )
    test_pos, test_neg = collect_predictions(model, "test")
    report = {"threshold": threshold, "validation": val_report,
              "test": performance(test_pos, test_neg, threshold)}
    vehicle_review = DATA / "vehicle_review"
    vehicle_manifest = vehicle_review / "manifest.csv"
    if vehicle_manifest.is_file():
        with vehicle_manifest.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        scores = list(top_predictions(model, [vehicle_review / row["image"] for row in rows]))
        by_scene = {}
        for row, (score, _) in zip(rows, scores, strict=True):
            group = by_scene.setdefault(row["scene"], {"negative_images": 0, "false_alarms": 0})
            group["negative_images"] += 1
            group["false_alarms"] += int(score >= threshold)
        report["external_vehicle_review"] = by_scene
        report["vehicle_review_used_to_diagnose_full_frame_predictions"] = True
    report["maximum_box_frame_fraction"] = MAX_BOX_AREA
    legacy_sample = RUN / "legacy_negative_sample.json"
    if legacy_sample.is_file():
        previous = {row["image"]: row for row in json.loads(legacy_sample.read_text(encoding="utf-8"))}
        matching = [(path, score, iou) for path, score, iou in test_neg if path.name in previous]
        if len(matching) == len(previous):
            report["matched_legacy_negative_sample"] = {
                "negative_images": len(matching),
                "previous_false_alarms": sum(row["false_alarm"] for row in previous.values()),
                "current_false_alarms": sum(score >= threshold for _, score, _ in matching),
            }
    temporary = METRICS.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(METRICS)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--evaluate", action="store_true")
    options = parser.parse_args()
    prepare_backgrounds()
    if not options.evaluate:
        train_model(options.epochs)
    evaluate()
