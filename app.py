"""Live helmet check: watch the site entrance by camera and say who may enter."""

import csv
import io
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from flask import (Flask, Response, abort, jsonify, redirect, render_template,
                   request, send_from_directory, url_for)
from PIL import Image, ImageDraw

from detector import ALLOWED, BLOCKED, CHECK, HelmetDetector
from live import LiveSession, gate_status

COLOURS = {ALLOWED: "#15803d", BLOCKED: "#b91c1c", CHECK: "#b45309"}
MAX_SIDE = 2000
COLUMNS = ("session", "checked_at", "worker", "decision", "helmet_score",
           "reason", "image")


def explain(decision, score):
    if decision == BLOCKED:
        return ("No safety helmet detected. This worker is not allowed to enter "
                "the building: without a helmet they are not protected from "
                "falling objects or head impacts. They must put on a helmet and "
                "be checked again before going in.")
    if decision == ALLOWED:
        return "Safety helmet detected. Helmet check passed."
    if score is None:
        return ("The worker's head could not be seen clearly. Do not allow entry "
                "until a supervisor has checked them.")
    return ("The system is not sure this is a safety helmet. Do not allow entry "
            "until a supervisor has checked.")


def save_worker_image(image, result, path):
    """Save the worker's part of the frame with their head outlined."""
    x1, y1, x2, y2 = result["box"]
    pad = 0.15 * max(x2 - x1, y2 - y1)
    if result["box"] == result["head"]:
        pad *= 4
    left, top = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    right, bottom = min(image.width, int(x2 + pad)), min(image.height, int(y2 + pad))
    crop = image.crop((left, top, max(right, left + 1), max(bottom, top + 1)))
    if result["head"]:
        hx1, hy1, hx2, hy2 = result["head"]
        ImageDraw.Draw(crop).rectangle(
            (hx1 - left, hy1 - top, hx2 - left, hy2 - top),
            outline=COLOURS[result["decision"]], width=max(2, crop.width // 100))
    crop.save(path, quality=88)


def create_app(detector=None, data_dir=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    data = Path(data_dir or Path(__file__).parent / "data").resolve()
    images = data / "images"
    images.mkdir(parents=True, exist_ok=True)
    state = {"detector": detector}
    sessions = {}

    def query(sql, args=()):
        db = sqlite3.connect(data / "checks.db")
        db.row_factory = sqlite3.Row
        try:
            with db:
                return db.execute(sql, args).fetchall()
        finally:
            db.close()

    query(f"CREATE TABLE IF NOT EXISTS checks (id INTEGER PRIMARY KEY, {', '.join(COLUMNS)})")
    # Where the worker count last restarted: only later records are counted.
    query("CREATE TABLE IF NOT EXISTS count_restarts (after_id INTEGER)")

    def load_detector():
        if state["detector"] is None:
            state["detector"] = HelmetDetector()
        return state["detector"]

    def require_same_site():
        # Browsers send Origin with a POST: refuse one made by another website.
        if request.headers.get("Origin") != request.host_url.rstrip("/"):
            abort(403)

    @app.get("/")
    def home():
        return render_template("live.html")

    @app.post("/live/start")
    def start():
        require_same_site()
        try:
            load_detector()
        except (FileNotFoundError, ImportError) as error:
            return jsonify(error=str(error)), 503
        while len(sessions) >= 5:
            sessions.pop(next(iter(sessions)), None)
        # Carry on from today's highest saved number, so stopping and starting
        # the camera does not make the next person "Worker 1" again.
        last = query("SELECT MAX(CAST(SUBSTR(worker, 8) AS INTEGER)) AS number "
                     "FROM checks WHERE checked_at LIKE ? AND id > "
                     "(SELECT COALESCE(MAX(after_id), 0) FROM count_restarts)",
                     (f"{datetime.now():%Y-%m-%d} %",))[0]["number"]
        name = uuid.uuid4().hex
        sessions[name] = LiveSession(last or 0)
        return jsonify(session=name)

    @app.post("/live/<name>/frame")
    def check_frame(name):
        """Check one camera frame. Only the picture behind a new decision is saved."""
        require_same_site()
        session = sessions.get(name)
        if session is None:
            return jsonify(error="This camera session has ended. Start the camera again."), 404
        try:
            frame = Image.open(io.BytesIO(request.get_data())).convert("RGB")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            return jsonify(error="The camera picture could not be read."), 400
        frame.thumbnail((MAX_SIDE, MAX_SIDE))
        with session.lock:
            people = session.update(load_detector().check(frame))

        def share(box):
            """Box as fractions of the frame, so the page can draw it at any size."""
            return box and [box[0] / frame.width, box[1] / frame.height,
                            box[2] / frame.width, box[3] / frame.height]

        saved, removed = [], []
        for person in people:
            if not person["is_new"]:
                continue
            row = {"session": name,
                   "checked_at": datetime.now().isoformat(" ", "seconds"),
                   "worker": f"Worker {person['number']}",
                   "decision": person["decision"], "helmet_score": person["score"],
                   "reason": explain(person["decision"], person["score"]),
                   "image": f"{uuid.uuid4().hex}.jpg"}
            save_worker_image(frame, person, images / row["image"])
            query(f"INSERT INTO checks ({', '.join(COLUMNS)}) "
                  f"VALUES ({', '.join('?' * len(COLUMNS))})", [row[c] for c in COLUMNS])
            saved.append(row)
            if person["decision"] == ALLOWED:
                # They have put a helmet on: this replaces their earlier readings.
                for old in query("DELETE FROM checks WHERE session = ? AND worker = ? "
                                 "AND decision != ? RETURNING image",
                                 (name, row["worker"], ALLOWED)):
                    (images / old["image"]).unlink(missing_ok=True)
                    removed.append(old["image"])
        return jsonify(gate=gate_status(people), saved=saved, removed=removed, people=[
            {"number": p["number"], "status": p["status"], "score": p["score"],
             "box": share(p["head"] or p["box"])} for p in people])

    @app.get("/log")
    def log():
        rows = query("SELECT * FROM checks WHERE decision != ? ORDER BY id DESC LIMIT 200",
                     (ALLOWED,))
        counts = {d: sum(r["decision"] == d for r in rows) for d in (BLOCKED, CHECK)}
        return render_template("log.html", rows=rows, counts=counts)

    @app.post("/log/clear")
    def clear_log():
        """Delete the stopped and needs-a-check records, and restart the worker count."""
        require_same_site()
        for row in query("DELETE FROM checks WHERE decision != ? RETURNING image", (ALLOWED,)):
            (images / row["image"]).unlink(missing_ok=True)
        query("DELETE FROM count_restarts")
        query("INSERT INTO count_restarts SELECT COALESCE(MAX(id), 0) FROM checks")
        for session in list(sessions.values()):
            session.restart_count()
        return redirect(url_for("log"))

    @app.get("/log.csv")
    def log_csv():
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(COLUMNS)
        writer.writerows([row[c] for c in COLUMNS]
                         for row in query("SELECT * FROM checks ORDER BY id"))
        return Response(out.getvalue(), mimetype="text/csv", headers={
            "Content-Disposition": "attachment; filename=live_helmet_checks.csv"})

    @app.get("/images/<name>")
    def image(name):
        return send_from_directory(images, name)

    return app


if __name__ == "__main__":
    # Local machine only: the app has no login and stores pictures of people.
    # Port 5051, so it can run beside the photo version on 5050.
    create_app().run(host="127.0.0.1", port=5051)
