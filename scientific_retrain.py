"""Reproduce the controlled second-round detector experiments."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from extinguisher_detection import collect_predictions, performance
from organize_inspection_data import DEST, SOURCES, read_image, visual_hash, detection_fingerprint
from plate_detection import load_yolo, RUN as PLATE_RUN
from triangle_detection import ROAD, HOLDOUT, polygon_boxes

ROOT = DEST.parent.parent
EXPERIMENT = ROOT / "model" / "scientific_v2"
DATA = ROOT / "data" / "scientific_v2"
FIRENET = "https://rdr.ucl.ac.uk/articles/dataset/FireNet/9137798"
PHANTOM = "https://universe.roboflow.com/phantom-ai/warning-triangle/dataset/2"
SETUP = {
    "extinguisher": (DEST / "fire_extinguisher", 320, (320, 448), .80),
    "triangle": (ROAD, 320, (320, 448, 640), 1.0),
    "plate": (DEST / "license_plate_jordan_real", 320, (320, 448), 1.0),
}


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def triangle_rows():
    used = set()
    for manifest in (ROAD / "manifest.csv", ROAD / "background/manifest.csv"):
        with manifest.open(encoding="utf-8") as file:
            used.update(row["source_item"] for row in csv.DictReader(file))
    with ZipFile(SOURCES / "phantom-warning-triangle-v2.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("train/images/") or not name.endswith(".jpg") or name in used:
                continue
            session = re.match(r"\d{4}(?:-\d{2}){5}", Path(name).name).group()
            if session in HOLDOUT:
                continue
            label = name.replace("/images/", "/labels/")[:-4] + ".txt"
            image = read_image(archive.read(name))
            boxes = polygon_boxes([row for row in archive.read(label).splitlines() if row.strip()],
                                  image.size)
            if boxes:
                yield name, image, boxes, PHANTOM, session


def fire_rows():
    with ZipFile(SOURCES / "FireNet-extinguisher-subset.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("images/"):
                continue
            label = "labels/" + Path(name).stem + ".xml"
            tree = ElementTree.fromstring(archive.read(label))
            w, h = (int(tree.findtext("size/" + axis)) for axis in ("width", "height"))
            image = read_image(archive.read(name))
            if abs((w / h) / (image.width / image.height) - 1) > .02:
                continue
            boxes = []
            for obj in tree.findall("object"):
                if obj.findtext("name") != "Fire_Extinguisher":
                    continue
                left, top, right, bottom = (
                    float(obj.findtext("bndbox/" + key)) / dim
                    for key, dim in zip(("xmin", "ymin", "xmax", "ymax"), (w, h, w, h))
                )
                if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
                    boxes.append(((left+right)/2, (top+bottom)/2, right-left, bottom-top))
            if boxes:
                yield name, image, boxes, FIRENET, "firenet"


def add_images(kind, base):
    output = DATA / kind
    manifest = output / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if any(not (output / row[key]).is_file() for row in rows for key in ("image", "label")):
            raise ValueError("Existing data import is incomplete")
        return len(rows)
    positives = []
    hashes = set()
    for path in sorted((base / "images").glob("*/*.jpg")):
        label = base / "labels" / path.parent.name / (path.stem + ".txt")
        boxes = [tuple(map(float, line.split()[1:])) for line in label.read_text().splitlines()]
        image = read_image(path.read_bytes())
        if kind == "extinguisher" and boxes:
            positives.append(detection_fingerprint(image, boxes))
        hashes.add(visual_hash(image))
    rows = []
    for path in (output/"images/train", output/"labels/train"):
        path.mkdir(parents=True, exist_ok=True)
    candidates = fire_rows() if kind == "extinguisher" else triangle_rows()
    for name, image, boxes, source, session in candidates:
        frame, obj = detection_fingerprint(image, boxes)
        if frame in hashes:
            continue
        if kind == "extinguisher" and any((frame ^ a).bit_count() <= 5 and
                                          (obj ^ b).bit_count() <= 6 for a, b in positives):
            continue
        original = hashlib.sha256(image.tobytes()).hexdigest()
        image.thumbnail((1280, 1280))
        stem = f"{kind}_{len(rows)+1:04}"
        path, label = Path("images/train")/(stem+".jpg"), Path("labels/train")/(stem+".txt")
        image.save(output/path, quality=94)
        (output/label).write_text("".join("0 "+" ".join(f"{v:.8f}" for v in box)+"\n"
                                         for box in boxes), encoding="ascii")
        rows.append(dict(image=path.as_posix(), label=label.as_posix(), source=source,
                         source_item=name, source_group=session, pixel_sha256=original))
        hashes.add(frame)
        positives.append((frame, obj))
    if not rows:
        raise ValueError(f"No additional valid {kind} images")
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def setup_config(kind, data, run):
    train = [data/"images/train", data/"background/images/train"]
    val = [data/"images/val", data/"background/images/val"]
    if kind == "triangle":
        train.insert(0, DEST/"warning_triangle/images/train")
    count = 0
    if kind in ("extinguisher", "triangle"):
        count = add_images(kind, data)
        train.append(DATA/kind/"images/train")
    def paths(folders):
        return "\n".join("  - " + json.dumps(path.as_posix()) for path in folders if path.is_dir())
    config = run/"data.yaml"
    config.write_text(f"train:\n{paths(train)}\nval:\n{paths(val)}\nnames:\n  0: {kind}\n", encoding="utf-8")
    stats = {"additional_training_images": count,
             "train_images": sum(len(list(path.glob("*.jpg"))) for path in train),
             "val_images": sum(len(list(path.glob("*.jpg"))) for path in val),
             "evaluation_manifest": str(data.relative_to(ROOT))}
    write_json(run/"dataset_summary.json", stats)
    return config


def interval(value, total):
    if not total:
        return None
    p = value/total
    z = 1.95996398454
    denominator = 1 + z*z/total
    center = p + z*z/(2*total)
    spread = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))
    return [(center-spread)/denominator, (center+spread)/denominator]


def evaluate(kind, run, data, sizes, area):
    checkpoint = run/"training/weights/best.pt"
    model = load_yolo()(checkpoint)
    grid = []
    for size in sizes:
        positives, negatives = collect_predictions(model, "val", data=data,
                                                   image_size=size, max_box_area=area)
        for level in list(range(5, 100, 5)) + [99]:
            result = performance(positives, negatives, level/100)
            grid.append((size, level/100, result))
    size, threshold, val = max(grid, key=lambda row: (
        row[2]["false_alarms"] <= .10*row[2]["negative_images"],
        row[2]["localized_at_iou_50"], -row[2]["false_alarms"], -row[0], row[1],
    ))
    positives, negatives = collect_predictions(model, "test", data=data,
                                               image_size=size, max_box_area=area)
    result = performance(positives, negatives, threshold)
    n, localized = result["positive_images"], result["localized_at_iou_50"]
    m, false = result["negative_images"], result["false_alarms"]
    result["localized_fraction"] = localized/n
    result["localized_wilson_95_image_level"] = interval(localized, n)
    result["false_alarm_fraction"] = false/m if m else None
    result["false_alarm_wilson_95_image_level"] = interval(false, m)
    metrics = {"checkpoint": checkpoint.relative_to(ROOT).as_posix(), "image_size": size,
               "threshold": threshold, "validation": val, "test": result,
               "scope": "One image-level top box, IoU >= 0.50. Frame correlations not reflected in intervals.",
               "target_point_estimate_met": localized/n > .80,
               "target_with_negative_check": localized/n > .80 and bool(m) and false/m <= .10}
    write_json(run/"held_out_metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=SETUP)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    data, input_size, sizes, area = SETUP[args.kind]
    run = EXPERIMENT/args.kind
    run.mkdir(parents=True, exist_ok=True)
    config = setup_config(args.kind, data, run)
    if args.prepare_only:
        return
    yolo = load_yolo()
    from ultralytics.models.yolo.detect import DetectionTrainer

    class Trainer(DetectionTrainer):
        def read_results_csv(self):
            if not self.csv.is_file():
                return {}
            with self.csv.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            return {name: [float(row[name]) for row in rows] for name in rows[0]}

    if (run/"training").exists():
        raise SystemExit(f"Existing run at {run/'training'}")
    yolo(PLATE_RUN/"yolo11n.pt").train(
        trainer=Trainer, data=str(config), imgsz=input_size, epochs=args.epochs, batch=16,
        workers=0, device="cpu", seed=42, freeze=10, optimizer="AdamW", lr0=.0015,
        mosaic=.15 if args.kind != "plate" else 0, close_mosaic=1, fliplr=0.0 if args.kind == "plate" else .5,
        plots=False, project=str(run), name="training", exist_ok=False,
    )
    evaluate(args.kind, run, data, sizes, area)


if __name__ == "__main__":
    main()

