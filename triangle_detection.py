"""Import, train and evaluate the warning triangle detector."""
import argparse
import csv
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
from zipfile import ZipFile

from PIL import Image, ImageOps

from extinguisher_detection import collect_predictions, performance, train_model
from organize_inspection_data import Dataset, DEST, SOURCES, normalized_box, read_image, validate
from plate_detection import detection_result, load_yolo
from train import ROOT

DATA = DEST / "warning_triangle"
ROAD = DATA / "phantom"
CONFIG = DATA / "detection.yaml"
RUN = ROOT / "model" / "triangle_run"
CHECKPOINT = RUN / "training" / "weights" / "best.pt"
METRICS = RUN / "held_out_metrics.json"
SAMPLE = RUN / "sample.jpg"
IMAGE_SIZE = 288
SOURCE = "https://universe.roboflow.com/phantom-ai/warning-triangle/dataset/2"
TOTALS = {"train": 400, "val": 50, "test": 50}
HOLDOUT = {
    "2022-11-17-15-35-41": "val",
    "2022-11-17-18-09-11": "val",
    "2022-11-17-15-43-50": "test",
    "2022-11-17-18-01-55": "test",
}


@cache
def detector():
    return load_yolo()(CHECKPOINT)


@cache
def calibration():
    return json.loads(METRICS.read_text(encoding="utf-8"))


def predict_triangle(raw):
    with Image.open(raw) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    settings = calibration()
    boxes = detector().predict(image, imgsz=settings.get("image_size", IMAGE_SIZE), conf=settings["threshold"],
                               rect=False, device="cpu", verbose=False)[0].boxes
    return detection_result("triangle", boxes)


def polygon_boxes(lines, image_size):
    width, height = image_size
    boxes = []
    for line in lines:
        class_id, *polygon = line.split()
        if class_id != b"0":
            continue
        values = list(map(float, polygon))
        if len(values) < 6 or len(values) % 2 or not all(map(math.isfinite, values)):
            raise ValueError("Invalid triangle polygon")
        xs, ys = values[::2], values[1::2]
        box = normalized_box((min(xs)*width, min(ys)*height, max(xs)*width, max(ys)*height),
                             width, height)
        if box is not None:
            boxes.append(box)
    return boxes


def prepare():
    if (ROAD / "import_summary.json").is_file():
        return
    dataset = Dataset("phantom", DATA)
    background = ROAD / "background"
    randomizer = random.Random(42)
    source_splits = {}
    negative_rows = []
    with ZipFile(SOURCES / "phantom-warning-triangle-v2.zip") as archive:
        members = sorted(name for name in archive.namelist()
                         if "/images/" in name and name.endswith(".jpg"))
        randomizer.shuffle(members)
        for name in members:
            filename = Path(name).name
            group = re.match(r"\d{4}(?:-\d{2}){5}", filename).group()
            split = HOLDOUT.get(group, "train")
            source_splits[group] = split
            label_name = name.replace("/images/", "/labels/")[:-4] + ".txt"
            lines = [line for line in archive.read(label_name).splitlines() if line.strip()]
            if lines and sum(row["split"] == split for row in dataset.rows) >= TOTALS[split]:
                continue
            image = read_image(archive.read(name))
            if lines:
                boxes = polygon_boxes(lines, image.size)
                dataset.add(image, boxes, split, SOURCE, name, group)
            else:
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                if digest in dataset.seen:
                    continue
                dataset.seen.add(digest)
                stem = f"road_background_{len(negative_rows)+1:04}"
                image_path = Path("images") / split / f"{stem}.jpg"
                label_path = Path("labels") / split / f"{stem}.txt"
                for path in (image_path, label_path):
                    (background / path).parent.mkdir(parents=True, exist_ok=True)
                image.save(background / image_path, quality=94)
                (background / label_path).write_bytes(b"")
                negative_rows.append({"image": image_path.as_posix(), "label": label_path.as_posix(),
                                      "split": split, "source": SOURCE, "source_item": name,
                                      "source_group": group, "pixel_sha256": digest})
    actual = {split: sum(row["split"] == split for row in dataset.rows) for split in TOTALS}
    if actual != TOTALS:
        raise ValueError(f"Not enough distinct positive frames: {actual}")
    dataset.finish()
    validate(DATA, ["phantom"])
    with (background / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(negative_rows[0]))
        writer.writeheader()
        writer.writerows(negative_rows)
    summary = {"positive": actual, "background": {
        split: sum(row["split"] == split for row in negative_rows) for split in TOTALS
    }, "recording_splits": source_splits, "source": SOURCE}
    (ROAD / "import_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def evaluate():
    model = detector()
    candidates = [i / 100 for i in range(5, 96, 5)] + [0.99]
    results = []
    for size in (IMAGE_SIZE, 448):
        val_pos, val_neg = collect_predictions(model, "val", data=ROAD, image_size=size, max_box_area=1.0)
        closeup_val, _ = collect_predictions(model, "val", data=DATA, image_size=size, max_box_area=1.0)
        results.extend((size, value, performance(val_pos, val_neg, value),
                        performance(closeup_val, [], value), val_pos)
                       for value in candidates)
    size, selected, validation, validation_closeup, val_pos = max(results, key=lambda item: (
        item[2]["false_alarms"] <= max(1, item[2]["negative_images"] // 20),
        item[2]["localized_at_iou_50"], item[3]["localized_at_iou_50"],
        -item[2]["false_alarms"], -item[0], item[1],
    ))
    test_pos, test_neg = collect_predictions(model, "test", data=ROAD, image_size=size, max_box_area=1.0)
    local_pos, _ = collect_predictions(model, "test", data=DATA, image_size=size, max_box_area=1.0)
    report = {"threshold": selected, "image_size": size, "validation": validation,
              "validation_closeup": validation_closeup,
              "road_test": performance(test_pos, test_neg, selected),
              "closeup_test": performance(local_pos, [], selected)}
    demo_candidates = [row for row in val_pos if row[1] >= selected and row[2] >= 0.5]
    if not demo_candidates:
        demo_candidates = [row for row in local_pos if row[1] >= selected and row[2] >= 0.5]
    if not demo_candidates:
        raise ValueError(f"No verified positive demo for the selected threshold: {report}")
    demo = max(demo_candidates, key=lambda row: row[1])
    shutil.copyfile(demo[0], SAMPLE)
    report["sample_source"] = demo[0].relative_to(DATA).as_posix()
    baseline = RUN / "legacy_closeup.json"
    if baseline.is_file():
        report["legacy_closeup_test"] = json.loads(baseline.read_text(encoding="utf-8"))
    temporary = METRICS.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(METRICS)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--evaluate", action="store_true")
    options = parser.parse_args()
    prepare()
    if not options.evaluate:
        train_model(options.epochs, config=CONFIG, run=RUN, image_size=IMAGE_SIZE)
    evaluate()
