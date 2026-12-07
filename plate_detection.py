"""Train and try the vehicle plate location detector."""
import argparse
import csv
from functools import cache
import json
import os
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/inspection_yolo"
RUN = ROOT / "model/plate_run"
CHECKPOINT = RUN / "training_trial/weights/best.pt"
SAMPLE = ROOT / "model/plate_sample.jpg"
IMAGE_SIZE = 224
JORDAN_RUN = ROOT / "model" / "plate_jordan_target80"
JORDAN_REPORT = JORDAN_RUN / "held_out_metrics.json"


def active_plate_settings():
    if JORDAN_REPORT.is_file():
        settings = json.loads(JORDAN_REPORT.read_text(encoding="utf-8"))
        checkpoint = JORDAN_RUN / settings["checkpoint"]
        sample = JORDAN_RUN / "sample.jpg"
        if checkpoint.is_file() and sample.is_file():
            return checkpoint, sample, settings["image_size"], settings["threshold"]
    return CHECKPOINT, SAMPLE, IMAGE_SIZE, 0.25


def load_yolo():
    dependencies = ROOT / ".plate-deps"
    if dependencies.is_dir() and str(dependencies) not in sys.path:
        sys.path.insert(0, str(dependencies))
    (RUN / "config").mkdir(parents=True, exist_ok=True)
    (RUN / "matplotlib").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(RUN / "config"))
    os.environ.setdefault("MPLCONFIGDIR", str(RUN / "matplotlib"))
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return YOLO


@cache
def inspection_model():
    return load_yolo()(active_plate_settings()[0])


def detection_result(label, boxes, max_area=1.0):
    detections = []
    if boxes is not None:
        for score, bounds in zip(boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True):
            left, top, right, bottom = bounds
            if 0 < (right - left) * (bottom - top) <= max_area:
                detections.append({"label": label, "bounds": bounds, "confidence": score})
    detections.sort(key=lambda result: result["confidence"], reverse=True)
    best = detections[0] if detections else {
        "label": f"{label}_review", "bounds": None, "confidence": None,
    }
    return {**best, "detections": detections}


def predict_plate(image):
    with Image.open(image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    model = inspection_model()
    _, _, image_size, confidence = active_plate_settings()
    result = model.predict(image, imgsz=image_size, conf=confidence, rect=False,
                           device="cpu", verbose=False)[0]
    return detection_result("plate", result.boxes)


def create_preview(model):
    jordan = sorted((DATA / "license_plate_jordan/images/test").glob("*.jpg"))
    external = sorted((DATA / "license_plate_extra/images/val").glob("*.jpg"))
    selected = [*jordan[::17][:3], *external[::37][:3]]
    if not selected:
        raise ValueError("No held-out plate samples.")
    candidates = model.predict(jordan, imgsz=IMAGE_SIZE, conf=0.25, device="cpu",
                               verbose=False, stream=True)
    candidate = max(candidates, key=lambda item: float(item.boxes.conf.max()) if len(item.boxes) else 0)
    shutil.copyfile(candidate.path, SAMPLE)
    grid = Image.new("RGB", (960, 560), "#edf3f5")
    for index, (source, result) in enumerate(zip(
        selected, model.predict(selected, imgsz=IMAGE_SIZE, conf=0.25, device="cpu", verbose=False)
    )):
        with Image.open(source) as opened:
            photo = opened.convert("RGB")
        photo.thumbnail((306, 250))
        width, height = photo.size
        drawing = ImageDraw.Draw(photo)
        for box, confidence in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist()):
            x1, y1, x2, y2 = box
            drawing.rectangle((x1*width, y1*height, x2*width, y2*height), outline="#ffbf47", width=3)
            drawing.text((x1*width+3, max(0, y1*height-12)), f"{confidence:.2f}",
                         fill="#ffdf86", stroke_width=1, stroke_fill="#17292f")
        x, y = (index % 3) * 320 + 7, (index // 3) * 280 + 20
        name = "Jordan synthetic test" if index < 3 else "Additional archive validation"
        ImageDraw.Draw(grid).text((x, y - 16), name, fill="#142d36")
        grid.paste(photo, (x, y))
    grid.save(RUN / "held_out_preview.jpg", quality=94)


def evaluate(model):
    reports = {}
    for name, config, split in (
        ("jordan_synthetic", DATA / "license_plates_combined.yaml", "test"),
        ("additional_archive", DATA / "license_plate_extra/data.yaml", "val"),
    ):
        metrics = model.val(data=str(config), split=split, imgsz=IMAGE_SIZE,
                            batch=12, device="cpu", workers=0, plots=False,
                            project=str(RUN), name=name, exist_ok=True)
        reports[name] = {
            "images": len(list((DATA / (
                "license_plate_jordan/images/test" if split == "test" else "license_plate_extra/images/val"
            )).glob("*.jpg"))),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        }
    (RUN / "held_out_metrics.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    create_preview(model)
    print(json.dumps(reports, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    model_type = load_yolo()
    if not args.evaluate:
        from ultralytics.models.yolo.detect import DetectionTrainer

        class PlateTrainer(DetectionTrainer):
            def read_results_csv(self):
                # Avoid loading a large native CSV library while saving weights.
                if not self.csv.is_file():
                    return {}
                with self.csv.open(encoding="utf-8", newline="") as file:
                    reader = csv.DictReader(file)
                    rows = list(reader)
                    return {name: [float(row[name]) for row in rows] for name in reader.fieldnames}

        model = model_type(RUN / "yolo11n.pt")
        model.train(trainer=PlateTrainer, data=str(DATA / "license_plates_combined.yaml"),
                    imgsz=IMAGE_SIZE, epochs=args.epochs, batch=16, workers=0, device="cpu", seed=42,
                    freeze=16, optimizer="AdamW", lr0=0.001, mosaic=0.2, close_mosaic=0,
                    fliplr=0.0, plots=False, project=str(RUN), name="training_trial", exist_ok=True)
    evaluate(model_type(CHECKPOINT))


if __name__ == "__main__":
    main()
