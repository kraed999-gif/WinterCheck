"""Convert FEAD's published polygons for the local image subset to YOLO boxes."""
import csv
import math
from pathlib import Path
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor

from fetch_extinguishers import download
from train import ROOT

ANNOTATIONS = "annotations/cvat_base/labels/train/"


def load_boxes(stem):
    try:
        raw = download(f"{ANNOTATIONS}{stem}.txt").decode("utf-8")
    except HTTPError as error:
        if error.code != 404:
            raise
        return stem, None

    boxes = []
    for line in raw.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] != "0" or len(parts) < 7 or len(parts) % 2 != 1:
            raise ValueError(f"Unexpected polygon in {stem}")
        coordinates = [float(value) for value in parts[1:]]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in coordinates):
            raise ValueError(f"Invalid coordinates in {stem}")
        x_values, y_values = coordinates[::2], coordinates[1::2]
        left, right = min(x_values), max(x_values)
        top, bottom = min(y_values), max(y_values)
        if left == right or top == bottom:
            raise ValueError(f"Empty bounding box in {stem}")
        values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        boxes.append("0 " + " ".join(f"{value:.8f}" for value in values))
    return stem, boxes or None


def main():
    folder = ROOT / "data" / "extinguisher"
    with (folder / "sources.csv").open(encoding="utf-8", newline="") as source:
        images = [Path(row["file_name"]).name for row in csv.DictReader(source)]
    if any(not (folder / name).is_file() for name in images):
        raise FileNotFoundError("Collect the extinguisher images before preparing labels.")
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(load_boxes, (Path(name).stem for name in images)))

    labels = folder / "labels"
    labels.mkdir(exist_ok=True)
    for stem, boxes in results:
        if boxes:
            (labels / f"{stem}.txt").write_text("\n".join(boxes) + "\n", encoding="utf-8")
    matched = sum(boxes is not None for _, boxes in results)
    print(f"Prepared {matched}/{len(results)} images with polygons.")
    for stem, boxes in results:
        if boxes is None:
            print(f"Missing positive annotation: {stem}")


if __name__ == "__main__":
    main()
