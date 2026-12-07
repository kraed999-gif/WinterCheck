"""Calibrate extinguisher detection on panels with other inspection objects."""
import argparse
import csv
import json
from functools import cache
from io import BytesIO
from pathlib import Path
from random import Random
from time import perf_counter

from PIL import Image, ImageOps
from equipment import overlap
import extinguisher_detection as fire
from plate_detection import load_yolo

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "model" / "extinguisher_combined"
FINE_TUNED = RUN / 'fine_tuned_frozen' / 'weights' / 'best.pt'
CANDIDATE = ROOT / "model/scientific_v2/extinguisher/training/weights/best.pt"
SETTINGS = RUN / "settings.json"


def truth(path):
    label = path.parent.parent.parent / "labels" / path.parent.name / (path.stem + ".txt")
    boxes = []
    for line in label.read_text(encoding="ascii").splitlines():
        _, x, y, w, h = map(float, line.split())
        boxes.append((x-w/2, y-h/2, x+w/2, y+h/2))
    return boxes


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def put(canvas, image, region, boxes=()):
    x, y, w, h = region
    image = ImageOps.contain(image, (w, h), Image.Resampling.LANCZOS)
    x += (w-image.width)//2
    y += (h-image.height)//2
    canvas.paste(image, (x, y))
    return [((x+a*image.width)/canvas.width, (y+b*image.height)/canvas.height,
             (x+c*image.width)/canvas.width, (y+d*image.height)/canvas.height)
            for a,b,c,d in boxes]


def examples(split, directory):
    rng = Random({"train": 983, "val": 1359, "test": 1173}[split])
    sources = ROOT / "data/inspection_yolo"
    source = fire.DATA
    triangle = sources / "warning_triangle/phantom/images" / split
    plate = sources / "license_plate_jordan_real/images" / split
    others = [sorted(folder.glob("*.jpg")) for folder in (triangle, plate)]
    assert all(others), [str(triangle), str(plate)]
    for group in others:
        rng.shuffle(group)
    positive = [(path, truth(path)) for path in sorted((source / "images" / split).glob("*.jpg"))]
    negatives = [(path, []) for path in sorted((source / "background/images" / split).glob("*.jpg"))]
    assert positive and negatives
    if split == 'train':
        rng.shuffle(positive)
        rng.shuffle(negatives)
        positive, negatives = positive[:390], negatives[:120]
    rows = []
    directory.mkdir(parents=True, exist_ok=True)
    for index, (path, boxes) in enumerate(positive + negatives):
        canvas = Image.new("RGB", (760, 510), "#313942")
        pos = rng.randrange(2)
        x_big, x_small = (0, 480) if pos == 0 else (280, 0)
        scale = rng.uniform(.82, 1)
        w = round(468*scale)
        h = round(496*scale)
        region = (x_big + (480-w)//2, (510-h)//2, w, h)
        fire_truth = put(canvas, read_image(path), region, boxes)
        other_truth = []
        for offset, (name, group) in enumerate(zip(("triangle","plate"), others)):
            item = group[index % len(group)]
            photograph = read_image(item)
            x1,y1,x2,y2 = max(truth(item),key=lambda box:(box[2]-box[0])*(box[3]-box[1]))
            left, top = max(0,x1-.12),max(0,y1-.12)
            right,bottom = min(1,x2+.12),min(1,y2+.12)
            crop = photograph.crop((round(left*photograph.width),round(top*photograph.height),
                                    round(right*photograph.width),round(bottom*photograph.height)))
            normalized = ((x1-left)/(right-left),(y1-top)/(bottom-top),
                          (x2-left)/(right-left),(y2-top)/(bottom-top))
            other_truth.append((name,put(canvas,crop,(x_small+8,offset*252+7,264,240),[normalized])[0]))
        output = directory / f"{index:03d}.jpg"
        canvas.save(output,quality=92)
        rows.append((output, fire_truth, other_truth))
    return rows


@cache
def candidate_model():
    return load_yolo()(CANDIDATE)


def propose(model, batch, size):
    for prediction in model.predict(batch, imgsz=size, conf=.05, rect=False, device="cpu", verbose=False):
        yield fire.strongest_localized_box(prediction.boxes)


def infer(rows, model, size):
    values=[]
    for start in range(0,len(rows),8):
        paths=rows[start:start+8]
        boxes=propose(model,[str(path) for path,_,_ in paths],size)
        for (_,expected,_),(score,box) in zip(paths,boxes,strict=True):
            iou=max((overlap(box,target) for target in expected),default=0) if box else 0
            values.append((bool(expected),score,iou))
    return values


def infer_tiled(rows, model, size):
    values = []
    for path, expected, _ in rows:
        hits = fire.combined_boxes(model, read_image(path), size, .05, "vertical")
        score = hits[0]["confidence"] if hits else 0
        iou = max((overlap(hits[0]["bounds"], box) for box in expected), default=0) if hits else 0
        values.append((bool(expected), score, iou))
    return values


def measure(values, threshold):
    positives=sum(present for present,_,_ in values)
    negatives=len(values)-positives
    localized=sum(present and score>=threshold and iou>=.5 for present,score,iou in values)
    false=sum(not present and score>=threshold for present,score,_ in values)
    return {"positive_images":positives,"localized_at_iou_50":localized,"negative_images":negatives,
            "false_alarms":false,"localization_rate":localized/positives,"false_alarm_rate":false/negatives}


def prepare_and_train():
    dataset = RUN / "train_panels"
    config = dataset / "data.yaml"
    if not config.exists():
        prepare_training_panels(dataset, config)
    model = candidate_model()
    from ultralytics.models.yolo.detect import DetectionTrainer

    class Trainer(DetectionTrainer):
        def read_results_csv(self):
            if not self.csv.is_file():
                return {}
            with self.csv.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            return {key: [float(row[key]) for row in rows] for key in rows[0]} if rows else {}

    model.train(trainer=Trainer, data=str(config), epochs=2, imgsz=320, batch=12, device="cpu",
                workers=0, freeze=10, project=str(RUN), name="fine_tuned_frozen", exist_ok=False,
                plots=False, mosaic=0, mixup=0, translate=.08, scale=.2, optimizer="AdamW", lr0=.001)
    print(FINE_TUNED, flush=True)


def prepare_training_panels(dataset, config):
    entries = {}
    for split in ("train", "val"):
        rows = examples(split, dataset / "images" / split)
        label_folder = dataset / "labels" / split
        label_folder.mkdir(parents=True, exist_ok=True)
        for image, expected, _ in rows:
            lines = [f"0 {(a+c)/2:.7f} {(b+d)/2:.7f} {c-a:.7f} {d-b:.7f}"
                     for a,b,c,d in expected]
            (label_folder / (image.stem+".txt")).write_text("\n".join(lines), encoding="ascii")
        entries[split] = f"images/{split}"
    config.write_text(f'path: "{dataset.as_posix()}"\ntrain: {entries["train"]}\n'
                      f'val: {entries["val"]}\nnames: [extinguisher]\n', encoding="ascii")

def vehicle_check(settings_path):
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    model = load_yolo()(ROOT/settings["checkpoint"])
    folder = fire.DATA / "vehicle_review"
    with (folder/"manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    records = []
    for row in rows:
        image = read_image(folder/row["image"])
        with (folder/row["image"]).open("rb") as raw:
            baseline = fire.predict_extinguisher(raw)["detections"]
        candidate = fire.combined_boxes(model, image, settings["image_size"], settings["threshold"], settings["layout"])
        records.append({"image": row["image"], "scene": row["scene"],
                        "baseline": bool(baseline), "candidate": bool(candidate)})
    report = {"negatives": len(records), "baseline_false_alarms": sum(r["baseline"] for r in records),
              "candidate_false_alarms": sum(r["candidate"] for r in records), "per_image": records}
    (RUN/"vehicle_negative_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-api", action="store_true")
    parser.add_argument("--tiles", action="store_true")
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--trained", action="store_true")
    parser.add_argument("--baseline-api", action="store_true")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--vehicle-check", action="store_true")
    args=parser.parse_args()
    if args.vehicle_check:
        if not args.settings:
            parser.error("--vehicle-check requires --settings")
        vehicle_check(args.settings)
        return
    if args.fine_tune:
        prepare_and_train()
        return
    val=examples("val",RUN/"benchmark/val")
    test=examples("test",RUN/"benchmark/test")
    if args.combined_api:
        from app import predict
        if args.baseline_api:
            import app
            app.predict_combined_extinguisher = fire.predict_extinguisher
        if args.settings:
            settings = json.loads(args.settings.read_text(encoding="utf-8"))
            model = load_yolo()(ROOT/settings["checkpoint"])
            fire.combined_detector = lambda: (model, settings)
        detected=all_detected=0
        other_counts = dict.fromkeys(('triangle', 'plate'), 0)
        false=0
        times=[]
        for path, expected, others in test:
            start=perf_counter()
            hits=predict(path.read_bytes(),"all")["detections"]
            times.append(perf_counter()-start)
            ranked=sorted((hit for hit in hits if hit["label"]=="extinguisher"),key=lambda hit:hit["confidence"],reverse=True)
            fire_good=bool(expected and ranked and max(overlap(ranked[0]["bounds"],box) for box in expected)>=.5)
            detected+=fire_good
            false+=bool(not expected and ranked)
            other_results = {name: any(hit["label"]==name and overlap(hit["bounds"],target)>=.5
                                       for hit in hits) for name,target in others}
            if expected:
                for name, good in other_results.items():
                    other_counts[name] += good
            all_detected += bool(fire_good and all(other_results.values()))
        result={"other_localized":other_counts,"fire_localized":detected,"all_three_localized":all_detected,"positives":sum(bool(boxes) for _,boxes,_ in test),
                "false_alarms":false,"negatives":sum(not boxes for _,boxes,_ in test),
                "median_response_ms":round(sorted(times[1:])[len(times[1:])//2]*1000)}
        (RUN/("combined_api_baseline.json" if args.baseline_api else "combined_api_test.json")).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print(result)
        return
    original=fire.detector()
    base=measure(infer(test,original,fire.IMAGE_SIZE),fire.decision_threshold())
    choices=[]
    configurations = (("scientific",candidate_model(),(448,576)),) if args.tiles else (
        ("original",original,(320,448)),("scientific",candidate_model(),(320,448,576)))
    if args.trained:
        configurations = (("fine_tuned",load_yolo()(FINE_TUNED),(384,448,512)),)
    inference = infer_tiled if args.tiles else infer
    for model_name, model, sizes in configurations:
        for size in sizes:
            scores=inference(val,model,size)
            for level in (.10,.15,.20,.25,.30,.35,.40,.45,.50,.60):
                stats=measure(scores,level)
                rank=(stats["false_alarm_rate"]<=.10, stats["localization_rate"],-stats["false_alarm_rate"],-size,level)
                choices.append((rank,model_name,model,size,level,stats))
            print(f"Validated {model_name} at {size}",flush=True)
    _,name,model,size,threshold,validation=max(choices,key=lambda entry:entry[0])
    result=measure(inference(test,model,size),threshold)
    report={"scope":"Synthetic panels with held-out fire photos and separately sourced triangle and plate crops; top extinguisher box at IoU >= .50.",
            "checkpoint": {"scientific": CANDIDATE, "original": fire.CHECKPOINT, "fine_tuned": FINE_TUNED}[name].relative_to(ROOT).as_posix(),
            "image_size":size,"threshold":threshold,"layout":"vertical" if args.tiles else "full","validation":validation,"test":result,"baseline":base}
    report["enable"]=(result["localization_rate"]>.8 and result["false_alarm_rate"]<=.10
                      and result["localization_rate"]>base["localization_rate"])
    (RUN/("evaluation_fine_tuned.json" if args.trained else "evaluation_tiled.json" if args.tiles else "evaluation.json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()

