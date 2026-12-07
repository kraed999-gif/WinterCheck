"""Evaluate the two equipment detectors on labeled trunk photos."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from app import EXTINGUISHER_CHECKPOINT, EXTINGUISHER_METRICS, predict, triangle_ready

MODES = ("extinguisher", "triangle")
CASES = {
    "both": MODES,
    "extinguisher_only": ("extinguisher",),
    "triangle_only": ("triangle",),
    "neither": (),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(folder):
    if not (triangle_ready() and EXTINGUISHER_CHECKPOINT.is_file() and EXTINGUISHER_METRICS.is_file()):
        raise SystemExit("Both trained equipment detectors and their calibration reports are required.")
    images = sorted(path for path in folder.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"No photos under {folder}. See TRUNK_PILOT_AR.md for the folder layout.")

    entries = []
    digests = {}
    totals = {mode: Counter(dict.fromkeys(("detected", "missed", "false_alarm", "clear", "errors"), 0))
              for mode in MODES}
    for path in images:
        relative = path.relative_to(folder)
        if len(relative.parts) != 3 or relative.parts[1] not in CASES:
            raise SystemExit(f"Expected vehicle_id/case/photo: {relative}")
        expected = CASES[relative.parts[1]]
        with path.open("rb") as photo:
            digest = hashlib.file_digest(photo, "sha256").hexdigest()
        if digest in digests:
            raise SystemExit(f"Duplicate image: {relative} and {digests[digest]}")
        digests[digest] = relative
        entries.append((relative, expected))

    results = []
    for path, expected in entries:
        raw = (folder / path).read_bytes()
        decisions = {}
        for mode in MODES:
            present = mode in expected
            try:
                prediction = predict(raw, mode)
                found = prediction["label"] == mode and prediction["bounds"] is not None
                outcome = ("detected" if found else "missed") if present else ("false_alarm" if found else "clear")
                decisions[mode] = {"expected_present": present, "outcome": outcome, **prediction}
            except (OSError, ValueError) as error:
                outcome = "errors"
                decisions[mode] = {"expected_present": present, "outcome": outcome, "error": str(error)}
            totals[mode][outcome] += 1
        results.append({"photo": path.as_posix(), "checks": decisions})

    return {
        "vehicles": len({path.parts[0] for path, _ in entries}),
        "photos": len(entries),
        "cases": dict(Counter(path.parts[1] for path, _ in entries)),
        "presence_results": totals,
        "per_photo": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    report = run(options.photos)
    if options.output:
        with options.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "per_photo"}, indent=2))
