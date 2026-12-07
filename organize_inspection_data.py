"""Prepare separately trainable YOLO datasets for the winter inspection project."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import tarfile
import tempfile
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image, ImageEnhance, ImageOps

from train import ROOT, TIRE_ARCHIVE

DATA = ROOT / "data"
DEST = DATA / "inspection_yolo"
SOURCES = DATA / "_sources"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ("test", "val", "train")
JORDAN_PLATE_EXPORT = SOURCES / "jordan-bau-v1.yolov11.zip"
JORDAN_PLATE_SOURCE = "https://universe.roboflow.com/bau-l8e0s/number-plate-recognition-jordan"


def normalized_box(box, width, height):
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def read_image(raw):
    with Image.open(io.BytesIO(raw)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def visual_hash(image):
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    result = 0
    for row in range(8):
        for col in range(8):
            index = row * 9 + col
            result = (result << 1) | (pixels[index] > pixels[index + 1])
    return result


def detection_fingerprint(image, boxes):
    x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
    width, height = image.size
    region = image.crop((round((x - w/2) * width), round((y - h/2) * height),
                         round((x + w/2) * width), round((y + h/2) * height)))
    return visual_hash(image), visual_hash(region)


class Dataset:
    def __init__(self, category, destination=DEST):
        self.root = destination / category
        self.category = category
        self.rows = []
        self.seen = set()
        self.source_groups = {}
        self.visual_fingerprints = []
        self.filter_similar_extinguishers = False
        for split in SPLITS:
            for kind in ("images", "labels"):
                (self.root / kind / split).mkdir(parents=True, exist_ok=True)

    def add(self, image, boxes, split, source, name, group, kind="original"):
        boxes = [box for box in boxes if box is not None]
        if not boxes or min(image.size) < 24:
            return False
        key = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if key in self.seen or self.source_groups.get(group, split) != split:
            return False
        if self.category in ("license_plate", "legacy_license_plate", "license_plate_jordan_real",
                             "fire_extinguisher"):
            frame_hash, object_hash = detection_fingerprint(image, boxes)
            check_similarity = self.category != "fire_extinguisher" or self.filter_similar_extinguishers
            if check_similarity and any((frame_hash ^ frame).bit_count() <= 4 and
                                        (object_hash ^ target).bit_count() <= 5
                                        for frame, target in self.visual_fingerprints):
                return False
            self.visual_fingerprints.append((frame_hash, object_hash))
        filename = f"{self.category}_{len(self.rows) + 1:05}"
        image_path = self.root / "images" / split / f"{filename}.jpg"
        label_path = self.root / "labels" / split / f"{filename}.txt"
        image.save(image_path, quality=94, optimize=True)
        label_path.write_text("".join(
            "0 " + " ".join(f"{value:.8f}" for value in box) + "\n" for box in boxes
        ), encoding="ascii")
        self.seen.add(key)
        self.source_groups[group] = split
        self.rows.append({
            "image": image_path.relative_to(self.root).as_posix(),
            "label": label_path.relative_to(self.root).as_posix(),
            "split": split, "kind": kind, "source": source, "source_item": name,
            "source_group": group, "boxes": len(boxes), "pixel_sha256": key,
        })
        return True

    def finish(self):
        if not self.rows:
            raise ValueError(f"No images prepared for {self.category}")
        manifest = self.root / "manifest.csv"
        current = {row[key] for row in self.rows for key in ("image", "label")}
        if manifest.is_file():
            with manifest.open(encoding="utf-8", newline="") as old:
                paths = {row[key] for row in csv.DictReader(old) for key in ("image", "label")}
            for relative in paths - current:
                path = (self.root / relative).resolve()
                if path.is_relative_to(self.root.resolve()):
                    path.unlink(missing_ok=True)
        with manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        testing = "test: images/test\n" if any(row["split"] == "test" for row in self.rows) else ""
        (self.root / "data.yaml").write_text(
            "# Pass the absolute path to this YAML file when training.\n"
            f"train: images/train\nval: images/val\n{testing}"
            f"names:\n  0: {self.category}\n", encoding="utf-8"
        )
        counts = {split: {kind: sum(row["split"] == split and row["kind"] == kind
                                    for row in self.rows)
                          for kind in ("original", "composite")} for split in SPLITS}
        (self.root / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        print(self.category, len(self.rows), counts, flush=True)


def plates():
    temporary_dependency = Path(tempfile.gettempdir()) / "roadsafe-parquet"
    if temporary_dependency.is_dir():
        sys.path.insert(0, str(temporary_dependency))
    import pyarrow.parquet as pq

    dataset = Dataset("legacy_license_plate", SOURCES)
    randomizer = random.Random(42)
    source = "https://huggingface.co/datasets/justjuu/license-plate-detection"
    add_plate_evaluation(dataset, randomizer)
    for partition in ("train", "validation", "test"):
        table = pq.read_table(SOURCES / f"plate-{partition}.parquet")
        indexes = list(range(table.num_rows))
        randomizer.shuffle(indexes)
        for index in indexes:
            row = table.slice(index, 1).to_pylist()[0]
            name = row["image"]["path"]
            group = name.split(".rf.", 1)[0].lower()
            if not re.match(r"(?:carlongplate|cars)\d", group):
                continue
            image = read_image(row["image"]["bytes"])
            width, height = image.size
            boxes = [normalized_box((x, y, x+w, y+h), width, height)
                     for (x, y, w, h), category in zip(row["objects"]["bbox"],
                                                      row["objects"]["category"])
                     if category == 0]
            dataset.add(image, boxes, "train", source, name, group)
    dataset.finish()


def import_plate_archive(archive_path, category, source):
    dataset = Dataset(category)
    split_names = {"train": "train", "val": "val", "valid": "val", "test": "test"}
    skipped = {"unusable": 0, "duplicates_or_split_conflicts": 0}
    adjusted = 0
    with ZipFile(archive_path) as archive:
        images = []
        for name in archive.namelist():
            path = Path(name)
            if "/images/" not in name or path.suffix.lower() not in EXTENSIONS:
                continue
            partition = path.parent.parent.name if path.parent.name == "images" else path.parent.name
            if partition in split_names:
                images.append((SPLITS.index(split_names[partition]), name))

        for split_index, name in sorted(images):
            path = Path(name)
            label = name.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            try:
                image = read_image(archive.read(name))
                width, height = image.size
                boxes = []
                for line in archive.read(label).decode("utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    class_id, *coordinates = map(float, line.split())
                    if class_id != 0 or not all(map(math.isfinite, coordinates)):
                        raise ValueError("Invalid plate label")
                    if len(coordinates) == 4:
                        x, y, w, h = coordinates
                        left, top, right, bottom = x-w/2, y-h/2, x+w/2, y+h/2
                    elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                        xs, ys = coordinates[::2], coordinates[1::2]
                        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
                    else:
                        raise ValueError("Expected a box or polygon")
                    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                        adjusted += 1
                    boxes.append(normalized_box((left*width, top*height, right*width, bottom*height),
                                                width, height))
                if not boxes or any(box is None for box in boxes):
                    raise ValueError("Missing or tiny plate label")
            except (OSError, ValueError, KeyError):
                skipped["unusable"] += 1
                continue
            group = path.stem.split("___", 1)[0].split(".rf.", 1)[0].lower()
            if not dataset.add(image, boxes, SPLITS[split_index], source, name, group):
                skipped["duplicates_or_split_conflicts"] += 1
    if not {"train", "val"}.issubset({row["split"] for row in dataset.rows}):
        raise ValueError("The archive must produce usable training and validation images.")
    dataset.finish()
    report = {"archive_images": len(images), "imported": len(dataset.rows),
              "boxes_clipped_to_image": adjusted, "skipped": skipped}
    (dataset.root / "import_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


def xml_boxes(annotation, include):
    boxes = []
    for obj in annotation.findall("object"):
        category = re.sub(r"[^a-z]", "", obj.findtext("name", "").lower())
        if category in include:
            bounds = obj.find("bndbox")
            boxes.append(tuple(float(bounds.findtext(key))
                               for key in ("xmin", "ymin", "xmax", "ymax")))
    return boxes


def add_plate_evaluation(dataset, randomizer):
    source = "https://www.kaggle.com/datasets/andrewmvd/car-plate-detection"
    with ZipFile(SOURCES / "plate-evaluation.zip") as archive:
        images = {Path(name).stem: name for name in archive.namelist()
                  if Path(name).suffix.lower() in EXTENSIONS}
        annotations = sorted(name for name in archive.namelist()
                             if Path(name).suffix.lower() == ".xml")
        randomizer.shuffle(annotations)
        for index, annotation in enumerate(annotations):
            name = images[Path(annotation).stem]
            image = read_image(archive.read(name))
            source_boxes = xml_boxes(ElementTree.fromstring(archive.read(annotation)),
                                     {"licence", "license", "licenseplate", "licenceplate"})
            boxes = [normalized_box(box, *image.size) for box in source_boxes]
            split = "test" if index % 2 else "val"
            dataset.add(image, boxes, split, source, name, f"kaggle/{Path(name).stem}")


def extinguishers(target_class, destination=DEST):
    dataset = Dataset("fire_extinguisher", destination)
    source = "https://zenodo.org/records/18067669"
    randomizer = random.Random(42)
    with ZipFile(SOURCES / "FF-dataset.zip") as archive:
        members = set(archive.namelist())
        positives = {split: [] for split in SPLITS}
        for name in sorted(members):
            path = Path(name)
            if not name.startswith("FF-dataset/images/") or path.suffix.lower() not in EXTENSIONS:
                continue
            label = str(path.with_suffix(".txt")).replace("\\", "/").replace("/images/", "/labels/")
            if label not in members:
                continue
            boxes = []
            for line in archive.read(label).decode("utf-8-sig").splitlines():
                tokens = line.split()
                if len(tokens) == 5 and int(tokens[0]) == target_class:
                    boxes.append(tuple(map(float, tokens[1:])))
            if boxes:
                partition = path.parent.name.lower()
                split = {"train": "train", "test": "test", "val": "val", "valid": "val"}[partition]
                positives[split].append((name, boxes))
        if not positives["val"]:
            randomizer.shuffle(positives["train"])
            amount = max(1, round(len(positives["train"]) * 0.15))
            positives["val"] = positives["train"][:amount]
            positives["train"] = positives["train"][amount:]
        for split in SPLITS:
            for name, boxes in positives[split]:
                image = read_image(archive.read(name))
                w, h = image.size
                normalized = [normalized_box(((x - bw/2)*w, (y - bh/2)*h,
                                               (x + bw/2)*w, (y + bh/2)*h), w, h)
                              for x, y, bw, bh in boxes]
                dataset.add(image, normalized, split, source, name, f"ff/{Path(name).stem}")
    add_indoor_extinguishers(dataset)
    add_fead_extinguishers(dataset)
    add_extended_extinguishers(dataset)
    dataset.finish()


def add_extended_extinguishers(dataset):
    dataset.filter_similar_extinguishers = True
    add_extinguisher_export(dataset, "FireSafetyNet-detection.zip", 3,
                            "https://zenodo.org/records/13358169", "firesafetynet")
    add_extinguisher_export(dataset, "Fire-ART-extinguisher-subset.zip", 0,
                            "https://zenodo.org/records/17102363", "fire-art")


def add_indoor_extinguishers(dataset):
    source = "https://data.mendeley.com/datasets/3ggxwf2vpr/2"
    with ZipFile(SOURCES / "indoor-objects.zip") as archive:
        pictures = {}
        annotations = []
        for name in archive.namelist():
            path = Path(name)
            if path.suffix.lower() in EXTENSIONS:
                pictures[(path.parent.name, path.stem)] = name
        for name in sorted(archive.namelist()):
            path = Path(name)
            if path.suffix.lower() != ".xml" or path.parent.name not in (
                "train", "valid", "val", "test"
            ):
                continue
            image_name = pictures.get((path.parent.name, path.stem))
            if image_name is None:
                continue
            annotation = ElementTree.fromstring(archive.read(name))
            boxes = xml_boxes(annotation, {"fireextinguisher"})
            if boxes:
                split = "val" if path.parent.name == "valid" else path.parent.name
                group = "indoor/" + path.stem.split(".rf.", 1)[0].lower()
                annotations.append((split, image_name, boxes, group))
        for split in SPLITS:
            for partition, name, boxes, group in annotations:
                if partition != split or group in dataset.source_groups:
                    continue
                image = read_image(archive.read(name))
                dataset.add(image, [normalized_box(box, *image.size) for box in boxes],
                            split, source, name, group)


def add_fead_extinguishers(dataset):
    source = "https://huggingface.co/datasets/ngannguyenthituyet092/fire-extinguisher-accessibility-dataset"
    extended = SOURCES / "fead"
    existing = DATA / "extinguisher"
    photos = {path.name: path for directory in (existing, extended) for path in directory.glob("*.jpg")}
    for name, path in sorted(photos.items()):
        if path.parent == extended:
            label = path.with_suffix(".txt")
            if not label.is_file():
                continue
            boxes = []
            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                yolo_class, *values = map(float, line.split())
                if yolo_class != 0 or len(values) < 6 or len(values) % 2:
                    continue
                xs, ys = values[::2], values[1::2]
                boxes.append(normalized_box((min(xs)*1000, min(ys)*1000,
                                             max(xs)*1000, max(ys)*1000), 1000, 1000))
        else:
            label = existing / "labels" / f"{path.stem}.txt"
            if not label.is_file():
                continue
            boxes = [tuple(map(float, line.split()[1:]))
                     for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        image = read_image(path.read_bytes())
        dataset.add(image, boxes, "train", source, name, f"fead/{path.stem}")


def add_extinguisher_export(dataset, archive_name, class_id, source, source_key):
    additions = 0
    exclusions = {}
    if source_key == "fire-art":
        exclusions = json.loads((SOURCES / "fire-art-extinguisher-exclusions.json").read_text(encoding="utf-8"))
    with ZipFile(SOURCES / archive_name) as archive:
        members = set(archive.namelist())
        candidates = []
        for name in sorted(members):
            path = Path(name)
            if path.parent.name != "images" or path.suffix.lower() not in EXTENSIONS:
                continue
            annotation = name.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if annotation not in members:
                continue
            split = "val" if path.parent.parent.name == "valid" else "train"
            candidates.append((SPLITS.index(split), name, annotation))

        for split_index, name, annotation in sorted(candidates):
            path = Path(name)
            excluded = exclusions.get(path.name, [])
            if isinstance(excluded, str):
                continue
            stem = path.stem.split(".rf.", 1)[0]
            if source_key == "firesafetynet":
                stem = re.sub(r"(?:_1)?_jpg$", "", stem)
            group = f"{source_key}/{stem.lower()}"
            if group in dataset.source_groups:
                continue
            lines = archive.read(annotation).decode("utf-8-sig").splitlines()
            coordinates = [list(map(float, line.split()[1:]))
                           for index, line in enumerate(lines)
                           if index not in excluded and line.split()[:1] == [str(class_id)]]
            if not coordinates:
                continue
            image = read_image(archive.read(name))
            image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            width, height = image.size
            boxes = []
            for values in coordinates:
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"Invalid coordinates in {annotation}")
                if len(values) == 4:
                    x, y, w, h = values
                    bounds = (x - w/2, y - h/2, x + w/2, y + h/2)
                elif len(values) >= 6 and len(values) % 2 == 0:
                    xs, ys = values[::2], values[1::2]
                    bounds = (min(xs), min(ys), max(xs), max(ys))
                else:
                    raise ValueError(f"Invalid box or polygon in {annotation}")
                left, top, right, bottom = bounds
                boxes.append(normalized_box((left * width, top * height, right * width,
                                             bottom * height), width, height))
            if dataset.add(image, boxes, SPLITS[split_index], source, name, group):
                additions += 1
    print(f"{archive_name}: accepted {additions} labeled images", flush=True)


def triangles():
    dataset = Dataset("warning_triangle")
    randomizer = random.Random(42)
    source = "https://nullmax-vision.github.io/"
    originals = []
    with tarfile.open(DATA / "triangle-source.download") as archive:
        names = sorted(member.name for member in archive.getmembers()
                       if member.isfile() and "/image/" in member.name)
        for member in names:
            image = read_image(archive.extractfile(member).read())
            mask_member = member.replace("/image/", "/mask/")
            with Image.open(archive.extractfile(mask_member)) as raw_mask:
                mask = raw_mask.convert("L").point(lambda value: 255 if value >= 128 else 0)
            box = mask.getbbox()
            if box and mask.size == image.size:
                originals.append((Path(member).name, image, mask, box))
    randomizer.shuffle(originals)
    held_out = originals[:14]
    training = originals[14:]
    # The public ROD archive contains close-up object crops rather than full station scenes.
    for group, photos in (("test", held_out[:7]), ("val", held_out[7:]), ("train", training)):
        for name, image, _, box in photos:
            dataset.add(image, [normalized_box(box, *image.size)], group, source, name, name)
    training_count = len(dataset.rows)
    with ZipFile(TIRE_ARCHIVE) as backgrounds:
        names = sorted(name for name in backgrounds.namelist()
                       if Path(name).suffix.lower() in EXTENSIONS)
        for index in range(700 - training_count):
            name, original, original_mask, shape_box = training[index % len(training)]
            crop, mask = original.crop(shape_box), original_mask.crop(shape_box)
            background_name = randomizer.choice(names)
            background = ImageOps.fit(read_image(backgrounds.read(background_name)), (640, 480))
            factor = randomizer.uniform(0.16, 0.68) * 480 / max(crop.size)
            size = tuple(max(4, round(value * factor)) for value in crop.size)
            x, y = randomizer.randrange(640 - size[0] + 1), randomizer.randrange(480 - size[1] + 1)
            object_image = ImageEnhance.Brightness(crop.resize(size)).enhance(randomizer.uniform(0.7, 1.2))
            resized_mask = mask.resize(size, Image.Resampling.NEAREST)
            if randomizer.random() < 0.5:
                object_image, resized_mask = ImageOps.mirror(object_image), ImageOps.mirror(resized_mask)
            background.paste(object_image, (x, y), resized_mask)
            box = normalized_box((x, y, x+size[0], y+size[1]), 640, 480)
            dataset.add(background, [box], "train", source,
                        f"{name} on {background_name}", name, "composite")
    dataset.finish()


def validate(destination=DEST, categories=None):
    if categories is None:
        categories = ["fire_extinguisher", "warning_triangle", "license_plate_jordan"]
        categories.extend(category for category in ("license_plate_extra", "license_plate_jordan_real")
                          if (destination / category).is_dir())
    for category in categories:
        folder = destination / category
        seen = set()
        groups = {}
        with (folder / "manifest.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            group, split = row["source_group"], row["split"]
            if row["pixel_sha256"] in seen or groups.get(group, split) != split:
                raise ValueError(f"Duplicate or cross-split source in {category}: {row['image']}")
            seen.add(row["pixel_sha256"])
            groups[group] = split
            with Image.open(folder / row["image"]) as image:
                image.load()
            boxes = (folder / row["label"]).read_text(encoding="ascii").splitlines()
            if not boxes or len(boxes) != int(row["boxes"]):
                raise ValueError(f"Missing label in {category}: {row['label']}")
            for box in boxes:
                label, x, y, width, height = map(float, box.split())
                if not (label == 0 and width > 0 and height > 0
                        and -1e-7 <= x - width / 2 <= x + width / 2 <= 1 + 1e-7
                        and -1e-7 <= y - height / 2 <= y + height / 2 <= 1 + 1e-7):
                    raise ValueError(f"Invalid box in {category}: {row['label']}")
        for kind in ("images", "labels"):
            column = "image" if kind == "images" else "label"
            actual = {path.relative_to(folder).as_posix()
                      for path in (folder / kind).glob("*/*") if path.is_file()}
            if actual != {row[column] for row in rows}:
                raise ValueError(f"Directory and manifest differ in {category}/{kind}")
        print(f"{category}: verified {len(rows)} pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=("plates", "extra-plates", "jordan-real", "triangles",
                                             "extinguishers", "validate"))
    parser.add_argument("--extinguisher-class", type=int)
    parser.add_argument("--archive", type=Path)
    options = parser.parse_args()
    if options.category == "extinguishers":
        if options.extinguisher_class is None:
            parser.error("--extinguisher-class is required for the FF-Data archive.")
        extinguishers(options.extinguisher_class)
    elif options.category == "extra-plates":
        if options.archive is None:
            parser.error("--archive is required for extra-plates.")
        import_plate_archive(options.archive, "license_plate_extra", f"User upload: {options.archive.name}")
    elif options.category == "jordan-real":
        import_plate_archive(JORDAN_PLATE_EXPORT, "license_plate_jordan_real", JORDAN_PLATE_SOURCE)
    else:
        {"plates": plates, "triangles": triangles, "validate": validate}[options.category]()
