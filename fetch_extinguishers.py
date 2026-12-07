"""Collect a reproducible subset of the licensed Mendeley images mirrored by FEAD."""
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from PIL import Image

from train import ROOT

BASE = (
    "https://huggingface.co/datasets/"
    "ngannguyenthituyet092/fire-extinguisher-accessibility-dataset/resolve/main/"
)


def download(path):
    with urlopen(BASE + path, timeout=25) as response:
        return response.read()


def main():
    target = ROOT / "data" / "extinguisher"
    target.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(io.StringIO(download("metadata.csv").decode("utf-8-sig"))))
    base = [row for row in rows if row["subset"] == "base" and row["license"] == "CC BY 4.0"
            and row["source_type"] == "Mendeley Data"]
    selected = base[::max(1, len(base) // 40)][:40]

    def save(row):
        raw = download(row["file_name"])
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        (target / row["file_name"].split("/")[-1]).write_bytes(raw)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(save, selected))
    with (target / "sources.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(f"Saved and validated {len(selected)} extinguisher images")


if __name__ == "__main__":
    main()
