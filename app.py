"""Local inspection prototype."""
import argparse
import json
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile
import webbrowser

import numpy as np
from PIL import Image, ImageOps

from equipment import MODEL_PATH, locate
from extinguisher_detection import CHECKPOINT as EXTINGUISHER_CHECKPOINT, METRICS as EXTINGUISHER_METRICS
from extinguisher_detection import predict_combined_extinguisher, predict_extinguisher
from plate_detection import active_plate_settings, predict_plate
from train import ROOT, TIRE_ARCHIVE, features
from triangle_detection import CHECKPOINT as TRIANGLE_CHECKPOINT, METRICS as TRIANGLE_METRICS
from triangle_detection import SAMPLE as TRIANGLE_SAMPLE, predict_triangle

MODEL = dict(np.load(ROOT / "model/tire.npz", allow_pickle=False))
MAX_UPLOAD = 8 * 1024 * 1024
EQUIPMENT_MODES = ("triangle",)
DETECTORS = {"extinguisher": predict_extinguisher, "triangle": predict_triangle, "plate": predict_plate}
MODES = ("tire", *DETECTORS, "brake", "all")
EQUIPMENT = {}
for kind in EQUIPMENT_MODES:
    path = MODEL_PATH.with_name(f"{kind}.npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as model:
            EQUIPMENT[kind] = (model["weights"], model["bias"])


def tire_sample():
    sample = ROOT / "model/tire_sample.jpg"
    if sample.is_file():
        return sample.read_bytes()
    split = ROOT / "model/split.json"
    if not TIRE_ARCHIVE.is_file() or not split.is_file():
        return None
    test = json.loads(split.read_text(encoding="utf-8"))["test"]
    with ZipFile(TIRE_ARCHIVE) as archive:
        raw = archive.read(test[0])
    output = BytesIO()
    with Image.open(BytesIO(raw)) as image:
        ImageOps.exif_transpose(image).convert("RGB").save(output, format="JPEG")
    return output.getvalue()


def inspection_mode(request):
    return parse_qs(request.query).get("mode", ["tire"])[0]


def triangle_ready():
    return TRIANGLE_CHECKPOINT.is_file() and TRIANGLE_METRICS.is_file()


def detector_ready(mode):
    if mode == "extinguisher":
        return EXTINGUISHER_CHECKPOINT.is_file() and EXTINGUISHER_METRICS.is_file()
    if mode == "triangle":
        return triangle_ready()
    return active_plate_settings()[0].is_file()


def predict(raw, mode):
    if len(raw) > MAX_UPLOAD:
        raise ValueError("Image exceeds 8 MB.")
    if mode == "brake":
        from evaluate_brake_lights_ensemble import classify

        state, bounds = classify(BytesIO(raw))
        label = "brake_review" if state == "abstain" else f"brake_{state}"
        markers = [{"label": "brake_vehicle", "bounds": bounds, "confidence": None}] if bounds else []
        return {"label": label, "detections": markers, "confidence": None}
    if mode == "all":
        unavailable = [name for name in DETECTORS if not detector_ready(name)]
        if unavailable:
            raise ValueError("Detection models unavailable: " + ", ".join(unavailable))
        detections = predict_combined_extinguisher(BytesIO(raw))["detections"]
        for name, detect in DETECTORS.items():
            if name != "extinguisher":
                detections.extend(detect(BytesIO(raw))["detections"])
        return {"label": "all" if detections else "all_review", "detections": detections}
    if mode in DETECTORS and (mode != "triangle" or triangle_ready()):
        return DETECTORS[mode](BytesIO(raw))
    if mode in EQUIPMENT_MODES:
        with Image.open(BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        bounds, score = locate(image, EQUIPMENT[mode], mode)
        label = mode if score >= 0.8 else "equipment_review"
        return {"label": label, "bounds": bounds if score >= 0.8 else None, "confidence": score if score >= 0.8 else None}
    values = features(raw)
    standardized = (values - MODEL["mean"]) / MODEL["scale"]
    logit = float(standardized @ MODEL["weights"] + MODEL["bias"])
    score = float(1 / (1 + np.exp(-np.clip(logit, -40, 40))))
    label = "review" if 0.35 < score < 0.65 else "good" if score >= 0.65 else "bad"
    confidence = {"good": score, "bad": 1 - score}.get(label)
    return {"label": label, "confidence": confidence}


class InspectionHandler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        request = urlsplit(self.path)
        path = request.path
        if path == "/":
            self.respond(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/wintercheck-dashboard.html":
            self.respond(200, (ROOT / "wintercheck-dashboard.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/wintercheck-report.html":
            self.respond(200, (ROOT / "wintercheck-report.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/assets/NotoSansArabic.ttf":
            self.respond(200, (ROOT / "assets/NotoSansArabic.ttf").read_bytes(), "font/ttf")
        elif path == "/api/sample":
            mode = inspection_mode(request)
            if mode != "tire" and mode in MODES:
                sample = active_plate_settings()[1] if mode == "plate" else MODEL_PATH.with_name(f"{mode}_sample.jpg")
                if mode == "triangle" and triangle_ready() and TRIANGLE_SAMPLE.is_file():
                    sample = TRIANGLE_SAMPLE
                if not sample.is_file():
                    self.respond(503, {"error": "صورة الاختبار لهذا البند غير متاحة."})
                    return
                self.respond(200, sample.read_bytes(), "image/jpeg")
                return
            raw = tire_sample()
            if raw is None:
                self.respond(503, {"error": "صورة الاختبار للإطار غير متاحة."})
                return
            self.respond(200, raw, "image/jpeg")
        else:
            self.respond(404, {"error": "المسار غير موجود"})

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/predict":
            self.respond(404, {"error": "المسار غير موجود"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_UPLOAD:
            self.respond(400, {"error": "اختاروا صورة حجمها أقل من 8 ميغابايت."})
            return
        mode = inspection_mode(request)
        if mode not in MODES:
            self.respond(400, {"error": "هذا البند غير مدعوم."})
            return
        if mode == "all" and not all(detector_ready(name) for name in DETECTORS):
            self.respond(503, {"error": "بعض مودلز الكشف غير متاحة."})
            return
        if mode in EQUIPMENT_MODES and mode not in EQUIPMENT and not triangle_ready():
            self.respond(503, {"error": "ملف المودل لهذا البند غير متاح."})
            return
        if mode == "extinguisher" and not (EXTINGUISHER_CHECKPOINT.is_file() and EXTINGUISHER_METRICS.is_file()):
            self.respond(503, {"error": "مودل كشف الطفاية لسه قيد التجهيز."})
            return
        if mode == "plate" and not active_plate_settings()[0].is_file():
            self.respond(503, {"error": "مودل كشف اللوحات غير متاح."})
            return
        raw = self.rfile.read(length)
        try:
            result = predict(raw, mode)
        except (OSError, ValueError, Image.DecompressionBombError):
            self.respond(422, {"error": "تعذّر قراءة الصورة."})
            return
        self.respond(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--analyze")
    parser.add_argument("--mode", choices=MODES, default="tire")
    options = parser.parse_args()
    if options.analyze:
        with open(options.analyze, "rb") as source:
            print(json.dumps(predict(source.read(MAX_UPLOAD + 1), options.mode)))
        raise SystemExit(0)
    address = ("127.0.0.1", 8765)
    with ThreadingHTTPServer(address, InspectionHandler) as server:
        url = f"http://{address[0]}:{address[1]}"
        print(url, flush=True)
        if options.open_browser:
            webbrowser.open(url)
        server.serve_forever()
