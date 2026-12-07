"""Create labeled simulations of Jordanian private-car plates for detection and OCR."""
import argparse
import csv
from functools import cache
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from PIL import features

from organize_inspection_data import DEST, ROOT, SOURCES, Dataset, normalized_box

# Pillow on Windows can lack Arabic shaping. The fallback contains the glyphs
# for الأردن in visual order, including the lam–alef ligature.
JORDAN_ARABIC = "الأردن" if features.check_feature("raqm") else "\ufee5\ufea9\ufead\ufef7\ufe8d"


@cache
def font(size, bold=False):
    filename = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / filename
    if not path.is_file():
        path = ROOT / "assets" / "NotoSansArabic.ttf"
    return ImageFont.truetype(str(path), size)


def draw_plate(code, serial, compact, randomizer):
    width, height = (340, 220) if compact else (520, 114)
    image = Image.new("RGB", (width, height), (227, 226, 222))
    draw = ImageDraw.Draw(image)
    white = randomizer.randrange(216, 253)
    ink = (24, 24, 23)
    draw.rounded_rectangle((2, 2, width - 3, height - 3), radius=10,
                           fill=(white, white, max(0, white - 2)), outline=ink, width=4)
    if compact:
        draw.text((75, 42), JORDAN_ARABIC, font=font(27, True), fill=ink, anchor="mm")
        draw.text((263, 42), "JORDAN", font=font(22, True), fill=ink, anchor="mm")
        draw.text((170, 77), code, font=font(61, True), fill=ink, anchor="mm")
        draw.text((170, 159), serial, font=font(96, True), fill=ink, anchor="mm")
    else:
        draw.text((54, 35), JORDAN_ARABIC, font=font(28, True), fill=ink, anchor="mm")
        draw.text((54, 79), "JORDAN", font=font(19, True), fill=ink, anchor="mm")
        draw.line((109, 14, 109, 100), fill=(115, 115, 113), width=2)
        draw.text((313, 56), f"{code}-{serial}", font=font(84, True), fill=ink, anchor="mm")
    for x in (11, width - 12):
        draw.ellipse((x-2, height//2-2, x+2, height//2+2), fill=(124, 124, 123))
    return image


def replace_plate(image, source_box, plate, randomizer):
    x, y, width, height = source_box
    w, h = image.size
    x, y, width, height = x*w, y*h, width*w, height*h
    # Keep the photographed vehicle panel around its one annotated source plate.
    crop = (max(0, round(x - width*2.5)), max(0, round(y - max(height*4, width*1.15))),
            min(w, round(x + width*2.5)), min(h, round(y + max(height*4, width*1.15))))
    frame = image.crop(crop)
    scale = 640 / frame.width
    frame = frame.resize((640, max(1, round(frame.height*scale))), Image.Resampling.LANCZOS)
    x, y, width, height = (x-crop[0])*scale, (y-crop[1])*scale, width*scale, height*scale
    # Paint over the complete original region, including its border, before pasting.
    wipe = (max(0, round(x-width*0.57)), max(0, round(y-height*0.63)),
            min(frame.width, round(x+width*0.57)), min(frame.height, round(y+height*0.63)))
    wipe_width, wipe_height = wipe[2]-wipe[0], wipe[3]-wipe[1]
    surrounding = frame.crop((max(0, wipe[0]-8), wipe[1], max(1, wipe[0]), wipe[3]))
    surround_color = surrounding.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    frame.paste(Image.new("RGB", (wipe_width, wipe_height), surround_color), wipe[:2])
    aspect = plate.width / plate.height
    plate_width = min(round(width * randomizer.uniform(0.94, 1.10)), round(frame.width * 0.86))
    plate_height = min(round(plate_width / aspect), round(frame.height * 0.72))
    if plate_height == round(frame.height * 0.72):
        plate_width = round(plate_height * aspect)
    sample = plate.resize((plate_width, plate_height), Image.Resampling.LANCZOS)
    sample = sample.filter(ImageFilter.GaussianBlur(randomizer.uniform(0.0, 0.9))).convert("RGBA")
    sample = sample.rotate(randomizer.uniform(-8.0, 8.0), Image.Resampling.BICUBIC, expand=True)
    left = max(0, min(frame.width-sample.width, round(x - sample.width/2)))
    top = max(0, min(frame.height-sample.height, round(y - sample.height/2)))
    frame.paste(sample, (left, top), sample)
    bounds = sample.getbbox()
    box = (left+bounds[0], top+bounds[1], left+bounds[2], top+bounds[3])
    return frame, box


def prepare():
    archive = SOURCES / "legacy_license_plate"
    if not archive.is_dir():
        archive = DEST / "license_plate"
    with (archive / "manifest.csv").open(encoding="utf-8", newline="") as file:
        backgrounds = list(csv.DictReader(file))
    dataset = Dataset("license_plate_jordan")
    randomizer = random.Random(962)
    limits = {"train": 700, "val": 75, "test": 75}
    used_numbers = set()
    ocr_rows = []
    for split in ("test", "val", "train"):
        candidates = [row for row in backgrounds
                      if row["split"] == split and int(row["boxes"]) == 1]
        randomizer.shuffle(candidates)
        count = 0
        for row in candidates:
            _, x, y, w, h = map(float, (archive / row["label"]).read_text().split())
            if w < 0.08 or h < 0.026 or x-w/2 < .012 or x+w/2 > .988:
                continue
            while True:
                code = str(randomizer.randint(10, 39))
                serial = str(randomizer.randint(1000, 99999))
                number = f"{code}-{serial}"
                if number not in used_numbers:
                    break
            used_numbers.add(number)
            with Image.open(archive / row["image"]) as source:
                backdrop = ImageOps.exif_transpose(source).convert("RGB")
            aspect = w*backdrop.width / (h*backdrop.height)
            compact = aspect < 2.25 or randomizer.random() < 0.27
            plate = draw_plate(code, serial, compact, randomizer)
            image, bounds = replace_plate(backdrop, (x,y,w,h), plate, randomizer)
            if not dataset.add(image, [normalized_box(bounds, *image.size)], split,
                               row["source"], row["source_item"], row["source_group"], "composite"):
                continue
            stem = Path(dataset.rows[-1]["image"]).stem
            crop = dataset.root / "ocr" / split / f"{stem}.jpg"
            crop.parent.mkdir(parents=True, exist_ok=True)
            image.crop(bounds).save(crop, quality=94)
            ocr_rows.append({"image": crop.relative_to(dataset.root).as_posix(), "number": number,
                             "split": split, "country": "JO", "kind": "synthetic",
                             "layout": "two_lines" if compact else "one_line"})
            count += 1
            if count == limits[split]:
                break
        if count != limits[split]:
            raise ValueError(f"{split}: {count} acceptable backgrounds, expected {limits[split]}")
    with (dataset.root / "ocr.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(ocr_rows[0]))
        writer.writeheader()
        writer.writerows(ocr_rows)
    dataset.finish()


def verify():
    directory = DEST / "license_plate_jordan"
    with (directory / "manifest.csv").open(encoding="utf-8", newline="") as manifest:
        labels = {Path(row["image"]).stem: row for row in csv.DictReader(manifest)}
    with (directory / "ocr.csv").open(encoding="utf-8", newline="") as manifest:
        entries = list(csv.DictReader(manifest))
    if len(entries) != len(labels) or len({row["number"] for row in entries}) != len(entries):
        raise ValueError("Unpaired or duplicated OCR number.")
    for entry in entries:
        image = Path(entry["image"])
        source = labels.pop(image.stem)
        if (entry["country"], entry["kind"], source["kind"], entry["split"]) != (
            "JO", "synthetic", "composite", source["split"]
        ):
            raise ValueError(f"Invalid provenance: {image}")
        self_code, serial = entry["number"].split("-")
        if not (len(self_code) == 2 and len(serial) in (4, 5) and
                self_code.isascii() and serial.isascii() and self_code.isdecimal() and serial.isdecimal()):
            raise ValueError(f"Invalid OCR label: {image}")
        with Image.open(directory / image) as crop:
            crop.load()
    if labels:
        raise ValueError("Detection entries lack OCR labels.")
    print(f"Jordanian plates: verified {len(entries)} OCR and detection pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    (verify if parser.parse_args().verify else prepare)()
