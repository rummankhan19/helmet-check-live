"""Tests for everything around the models, using a stand-in detector.

Run from the helmet-check-live folder: python -m unittest discover tests
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import create_app
from detector import ALLOWED, BLOCKED, CHECK, decide, match_workers
from live import CHECKING, LiveSession, gate_status


class FakeDetector:
    """Reads the answer from the photo's colour: red means no helmet."""

    def check(self, image):
        red, green, _ = image.getpixel((5, 5))
        if red < 50 and green < 50:
            return []
        score = 0.05 if red > green else 0.95
        return [{"box": (20, 20, 80, 180), "head": (35, 20, 65, 50),
                 "score": score, "decision": decide(score)}]


def photo(colour):
    out = io.BytesIO()
    Image.new("RGB", (100, 200), colour).save(out, "JPEG")
    out.seek(0)
    return out


class AppTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.client = create_app(FakeDetector(), self.folder.name).test_client()

    def frame(self, session, colour, **headers):
        return self.client.post(f"/live/{session}/frame", data=photo(colour).read(),
                                headers=headers or {"Origin": "http://localhost"})

    def test_live_camera_saves_one_record_per_decision(self):
        self.assertIn("Start camera", self.client.get("/").text)
        session = self.client.post("/live/start", headers={"Origin": "http://localhost"}).json["session"]
        replies = [self.frame(session, "red").json for _ in range(6)]
        self.assertEqual([r["gate"] for r in replies], [CHECKING] * 3 + [BLOCKED] * 3)
        self.assertEqual([len(r["saved"]) for r in replies], [0, 0, 0, 1, 0, 0])
        replies = [self.frame(session, "green").json for _ in range(5)]
        self.assertEqual([r["gate"] for r in replies], [CHECKING] * 3 + [ALLOWED] * 2)
        self.assertEqual(self.frame(session, "black").json["gate"], "empty")

        self.assertEqual(self.client.get("/log").text.count("<article"), 1)
        self.assertEqual(self.client.get("/log.csv").text.count("Worker 1"), 2)
        images = Path(self.folder.name, "images")
        self.assertEqual(len(list(images.iterdir())), 2)

        self.assertEqual(self.client.post("/log/clear").status_code, 403)
        html = self.client.post("/log/clear", headers={"Origin": "http://localhost"},
                                follow_redirects=True).text
        self.assertIn("No stopped workers on record", html)
        log = self.client.get("/log.csv").text
        self.assertIn("allowed", log)
        self.assertNotIn("blocked", log)
        self.assertEqual(len(list(images.iterdir())), 1)

    def test_live_camera_refuses_bad_requests(self):
        self.assertEqual(self.client.post("/live/start").status_code, 403)
        session = self.client.post("/live/start", headers={"Origin": "http://localhost"}).json["session"]
        self.assertEqual(self.frame(session, "red", Origin="http://other.example").status_code, 403)
        self.assertEqual(self.frame("unknown", "red").status_code, 404)
        bad = self.client.post(f"/live/{session}/frame", data=b"no", headers={"Origin": "http://localhost"})
        self.assertEqual(bad.status_code, 400)


class RulesTest(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual([decide(s) for s in (None, 0.2, 0.6, 0.9)],
                         [CHECK, BLOCKED, CHECK, ALLOWED])

    def test_each_person_gets_their_own_head(self):
        a, b = (0, 0, 100, 300), (200, 0, 300, 300)
        ha, hb = (30, 5, 70, 45), (230, 5, 270, 45)
        self.assertEqual(match_workers([(b, .9), (a, .9)], [(hb, .8), (ha, .8), (ha, .7)]),
                         [(a, ha), (b, hb)])

    def test_close_up_head_counts_as_worker(self):
        self.assertEqual(match_workers([], [((0, 0, 50, 50), .9)]),
                         [(None, (0, 0, 50, 50))])

    def test_missed_head_is_not_guessed(self):
        self.assertEqual(match_workers([((0, 0, 100, 300), .9)], []),
                         [((0, 0, 100, 300), None)])


def seen(x, decision):
    return {"box": (x, 0, x + 100, 300), "head": (x + 30, 5, x + 70, 45),
            "score": None, "decision": decision}


class LiveTest(unittest.TestCase):
    def test_walking_person_keeps_their_number(self):
        live = LiveSession()
        people = [live.update([seen(x, ALLOWED)])[0] for x in range(0, 200, 40)]
        self.assertEqual({p["number"] for p in people}, {1})
        self.assertEqual(people[-1]["status"], ALLOWED)

    def test_one_bad_frame_withdraws_permission_at_once(self):
        live = LiveSession()
        for _ in range(4):
            live.update([seen(0, ALLOWED)])
        self.assertEqual(live.update([seen(0, BLOCKED)])[0]["status"], CHECKING)

    def test_leaving_the_picture_restarts_the_check(self):
        live = LiveSession()
        for _ in range(4):
            live.update([seen(0, ALLOWED)])
        live.update([])
        self.assertEqual(live.update([seen(0, ALLOWED)])[0]["status"], CHECKING)

    def test_next_person_in_line_gets_their_own_record(self):
        live = LiveSession()
        saved = []
        for frame in [[seen(0, ALLOWED)]] * 4 + [[]] * 2 + [[seen(0, ALLOWED)]] * 4:
            saved += [p["number"] for p in live.update(frame) if p["is_new"]]
        self.assertEqual(saved, [1, 2])

    def test_everyone_in_view_must_pass(self):
        live = LiveSession()
        for _ in range(4):
            people = live.update([seen(0, ALLOWED), seen(400, BLOCKED)])
        self.assertEqual([p["number"] for p in people], [1, 2])
        self.assertEqual(gate_status(people), BLOCKED)
        self.assertEqual(gate_status(live.update([seen(0, ALLOWED), seen(800, ALLOWED)])), CHECKING)


if __name__ == "__main__":
    unittest.main()
