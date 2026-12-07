"""Loopback Flask service for WinterCheck's camera and inspection records."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
from threading import Lock, Thread
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4
import webbrowser

ROOT = Path(__file__).resolve().parent
for folder in (".plate-deps", ".live-deps"):
    if (ROOT / folder).is_dir():
        sys.path.insert(0, str(ROOT / folder))

import cv2
from flask import Flask, abort, jsonify, request, send_file
import numpy as np
from PIL import Image, ImageOps

import app as inspection
from plate_detection import active_plate_settings

app = Flask(__name__, static_folder=None)
app.config.update(MAX_CONTENT_LENGTH=inspection.MAX_UPLOAD, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
database = ROOT / "data" / "wintercheck_live.sqlite3"
model_lock = Lock()
live_limit = 512 * 1024
outcomes = {"pass", "fail", "review"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connection():
    database.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(database, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY, captured_at TEXT NOT NULL, mode TEXT NOT NULL,
                plate TEXT NOT NULL, vehicle_type TEXT NOT NULL, center TEXT NOT NULL,
                automatic TEXT NOT NULL, quality TEXT NOT NULL, evidence BLOB NOT NULL,
                status TEXT NOT NULL DEFAULT 'review', approved_at TEXT,
                reviewer TEXT, notes TEXT
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS audit (
                seq INTEGER PRIMARY KEY, inspection_id TEXT NOT NULL REFERENCES inspections(id),
                time TEXT NOT NULL, action TEXT NOT NULL, reviewer TEXT, notes TEXT
            )""")
            yield db
    finally:
        db.close()


@app.before_request
def local_requests():
    if request.method == "POST" and (
        request.headers.get("Sec-Fetch-Site") == "cross-site" or
        request.headers.get("Origin") not in (None, request.host_url.rstrip("/"))
    ):
        abort(403)


@app.after_request
def private_response(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="حجم الصورة يتجاوز الحد المسموح."), 413


@app.errorhandler(sqlite3.Error)
def database_error(error):
    app.logger.error("Database operation failed: %s", error)
    return jsonify(error="تعذّر الوصول إلى سجل الفحوصات. حاول مرة ثانية."), 503


@app.get("/")
@app.get("/wintercheck-dashboard.html")
@app.get("/wintercheck-report.html")
def page():
    path = ROOT / ("index.html" if request.path == "/" else request.path[1:])
    html = path.read_text(encoding="utf-8-sig")
    html = html.replace("</head>", '<link rel="stylesheet" href="/assets/live-camera.css"></head>', 1)
    return html.replace("</body>", '<script src="/assets/live-camera.js"></script></body>', 1)


@app.get("/assets/<asset>")
def live_asset(asset):
    if asset not in ("live-camera.js", "live-camera.css"):
        abort(404)
    return send_file(ROOT / "assets" / asset, max_age=0)


@app.get("/assets/NotoSansArabic.ttf")
def font():
    return send_file(ROOT / "assets" / "NotoSansArabic.ttf", mimetype="font/ttf")


@app.get("/api/live/available")
def available():
    return jsonify(available=True)


@app.get("/api/sample")
def sample():
    mode = get_mode()
    if mode == "tire":
        from zipfile import ZipFile

        with ZipFile(inspection.TIRE_ARCHIVE) as archive:
            raw = archive.read(inspection.TEST[0])
        output = BytesIO()
        with Image.open(BytesIO(raw)) as photo:
            ImageOps.exif_transpose(photo).convert("RGB").save(output, format="JPEG")
        output.seek(0)
        return send_file(output, mimetype="image/jpeg")
    path = active_plate_settings()[1] if mode == "plate" else ROOT / "model" / f"{mode}_sample.jpg"
    if mode == "triangle" and inspection.triangle_ready() and inspection.TRIANGLE_SAMPLE.is_file():
        path = inspection.TRIANGLE_SAMPLE
    if not path.is_file():
        return jsonify(error="الصورة التجريبية غير متاحة."), 503
    return send_file(path, mimetype="image/jpeg")


def get_mode():
    mode = request.args.get("mode", "tire")
    if mode not in inspection.MODES:
        raise ValueError("بند الفحص غير مدعوم.")
    return mode


@app.errorhandler(ValueError)
def bad_input(error):
    return jsonify(error=str(error)), 400


def analyze(raw, mode, *, live=False):
    required = inspection.DETECTORS if mode == "all" else (mode,) if mode in inspection.DETECTORS else ()
    for name in required:
        if not inspection.detector_ready(name):
            if name == "triangle" and mode == "triangle" and name in inspection.EQUIPMENT:
                continue
            return None, (jsonify(error="مودل الفحص المطلوب غير متاح."), 503)
    if not model_lock.acquire(blocking=not live):
        return None, (jsonify(error="محرك التحليل مشغول."), 429)
    try:
        return inspection.predict(raw, mode), None
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, (jsonify(error="تعذّرت قراءة الصورة. جرّب JPG أو PNG."), 422)
    finally:
        model_lock.release()


@app.post("/api/predict")
def predict_image():
    mode = get_mode()
    raw = request.get_data()
    if not raw:
        return jsonify(error="اختار صورة للفحص."), 400
    result, error = analyze(raw, mode)
    return error if error else jsonify(result)


def webcam_quality(raw):
    if not raw or len(raw) > live_limit or not raw.startswith(b"\xff\xd8"):
        raise ValueError("التقاط غير صالح. أعِد الالتقاط من الكاميرا.")
    try:
        with Image.open(BytesIO(raw)) as photo:
            if max(photo.size) > 1280:
                raise ValueError("حجم إطار الكاميرا غير مدعوم.")
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error, Image.DecompressionBombError) as exc:
        raise ValueError("تعذّر فتح إطار الكاميرا.") from exc
    if frame is None:
        raise ValueError("تعذّر فتح إطار الكاميرا.")
    height, width = frame.shape
    if width > 360:
        frame = cv2.resize(frame, (360, max(1, round(height * 360 / width))), interpolation=cv2.INTER_AREA)
    if float(frame.mean()) < 34:
        return "dark"
    if cv2.Laplacian(frame, cv2.CV_64F).var() < 26:
        return "blurred"
    return "ok"


@app.post("/api/live/frame")
def frame():
    mode = get_mode()
    raw = request.get_data()
    quality = webcam_quality(raw)
    if quality != "ok":
        return jsonify(quality=quality, label=None, detections=[])
    result, error = analyze(raw, mode, live=True)
    return error if error else jsonify(quality=quality, **result)


def input_text(values, key, limit, *, required=False):
    value = values.get(key, "")
    if not isinstance(value, str) or len(value.strip()) > limit or (required and not value.strip()):
        raise ValueError("تحقّق من الحقول المطلوبة وطول البيانات.")
    return value.strip()


@app.get("/api/live/reports")
def list_reports():
    with connection() as db:
        rows = db.execute("""SELECT id,captured_at,mode,plate,vehicle_type,center,status,approved_at
            FROM inspections ORDER BY captured_at DESC, id DESC""").fetchall()
    return jsonify([dict(row) for row in rows])


@app.post("/api/live/reports")
def create_report():
    mode = get_mode()
    capture_id = request.form.get("capture_id", "")
    if len(capture_id) != 32 or any(char not in "0123456789abcdef" for char in capture_id):
        raise ValueError("معرّف اللقطة غير صالح.")
    plate = input_text(request.form, "plate", 24, required=True)
    center = input_text(request.form, "center", 80, required=True)
    vehicle_type = input_text(request.form, "type", 40, required=True)
    upload = request.files.get("image")
    raw = upload.read(live_limit + 1) if upload else b""
    quality = webcam_quality(raw)
    identifier = "WC-LIVE-" + capture_id.upper()
    with connection() as db:
        current = db.execute("SELECT id FROM inspections WHERE id=?", (identifier,)).fetchone()
        if current:
            return jsonify(id=identifier)
    result = {"label": None, "detections": []}
    if quality == "ok":
        result, error = analyze(raw, mode)
        if error:
            return error
    timestamp = now()
    with connection() as db:
        inserted = db.execute("""INSERT OR IGNORE INTO inspections
            (id,captured_at,mode,plate,vehicle_type,center,automatic,quality,evidence)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (identifier,timestamp,mode,plate,vehicle_type,center,json.dumps(result),quality,raw))
        if inserted.rowcount:
            db.execute("INSERT INTO audit (inspection_id,time,action) VALUES (?,?,?)",
                       (identifier,timestamp,"capture_saved"))
    return jsonify(id=identifier), 201


@app.get("/api/live/reports/<identifier>")
def report(identifier):
    with connection() as db:
        row = db.execute("""SELECT id,captured_at,mode,plate,vehicle_type,center,automatic,quality,
            status,approved_at,reviewer,notes FROM inspections WHERE id=?""", (identifier,)).fetchone()
        if row is None:
            abort(404)
        events = db.execute("SELECT time,action,reviewer,notes FROM audit WHERE inspection_id=? ORDER BY seq",
                            (identifier,)).fetchall()
    result = dict(row)
    result["automatic"] = json.loads(result["automatic"])
    result["audit"] = [dict(event) for event in events]
    return jsonify(result)


@app.get("/api/live/reports/<identifier>/image")
def evidence(identifier):
    with connection() as db:
        row = db.execute("SELECT evidence FROM inspections WHERE id=?", (identifier,)).fetchone()
        if row is None:
            abort(404)
    return send_file(BytesIO(row["evidence"]), mimetype="image/jpeg")


@app.post("/api/live/reports/<identifier>/approve")
def approve(identifier):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError("بيانات المراجعة غير صالحة.")
    outcome = input_text(body, "status", 10, required=True)
    if outcome not in outcomes:
        raise ValueError("اختار نتيجة مراجعة صالحة.")
    reviewer = input_text(body, "reviewer", 80, required=True)
    notes = input_text(body, "notes", 600, required=True)
    timestamp = now()
    with connection() as db:
        update = db.execute("""UPDATE inspections SET status=?,approved_at=?,reviewer=?,notes=?
            WHERE id=? AND approved_at IS NULL""", (outcome,timestamp,reviewer,notes,identifier))
        if not update.rowcount:
            return jsonify(error="التقرير غير موجود أو سبق اعتماده. حدّث الصفحة."), 409
        db.execute("INSERT INTO audit (inspection_id,time,action,reviewer,notes) VALUES (?,?,?,?,?)",
                   (identifier,timestamp,"approved",reviewer,notes))
    return jsonify(id=identifier,status=outcome,approved_at=timestamp)


def open_when_ready(url, port):
    deadline = monotonic() + 15
    while monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/live/available", timeout=1) as response:
                ready = json.load(response).get("available") is True
        except (URLError, TimeoutError, ValueError):
            ready = False
        if ready:
            webbrowser.open(url)
            return
        sleep(0.25)
    print(f"Open WinterCheck manually at {url} once the service is ready.", flush=True)


if __name__ == "__main__":
    from waitress.server import create_server

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--database", type=Path, default=database, help=argparse.SUPPRESS)
    args = parser.parse_args()
    database = args.database
    url = f"http://127.0.0.1:{args.port}/?live=1&mode=all"
    print(url, flush=True)
    server = create_server(app, host="127.0.0.1", port=args.port, threads=4,
                           max_request_body_size=inspection.MAX_UPLOAD)
    if args.open_browser:
        Thread(target=open_when_ready, args=(url, args.port), daemon=True).start()
    server.run()

