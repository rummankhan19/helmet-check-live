"""Follow people across live camera frames and decide only when frames agree."""

import threading
from collections import deque

from detector import _overlap

FRAMES_TO_AGREE = 4     # checks in a row that must give the same answer
FORGET_AFTER = 2        # checks without seeing someone before dropping them, so the
                        # next person in line gets their own number and record
CHECKING = "checking"


def _same_person(old, new):
    """Compare position only. This does not recognise faces."""
    overlap = _overlap(old["box"], new["box"])
    if old["head"] and new["head"]:
        overlap = max(overlap, _overlap(old["head"], new["head"]))
    return overlap


class LiveSession:
    def __init__(self, last_number=0):
        self.lock = threading.Lock()
        self._tracks = []
        self._count = last_number

    def restart_count(self):
        """Forget everyone, so the next person seen is Worker 1."""
        with self.lock:
            self._tracks = []
            self._count = 0

    def update(self, results):
        """
        Take the detector's results for one frame.

        Returns one dict per person in view, with their number and status.
        "is_new" is True when a decision has just been reached and should be saved.
        """
        pairs = sorted(((_same_person(track["last"], result), t, r)
                        for t, track in enumerate(self._tracks)
                        for r, result in enumerate(results)), reverse=True)
        track_for, used = {}, set()
        for overlap, t, r in pairs:
            if overlap >= 0.2 and t not in used and r not in track_for:
                track_for[r] = self._tracks[t]
                used.add(t)

        for t, track in enumerate(self._tracks):
            if t not in used:
                # Someone else may step into this spot, so start checking again.
                track["missed"] += 1
                track["recent"].clear()

        people = []
        for r, result in enumerate(results):
            track = track_for.get(r)
            if track is None:
                self._count += 1
                track = {"number": self._count, "saved": None,
                         "recent": deque(maxlen=FRAMES_TO_AGREE)}
                self._tracks.append(track)
            track["last"], track["missed"] = result, 0
            track["recent"].append(result["decision"])
            agreed = (len(track["recent"]) == FRAMES_TO_AGREE
                      and len(set(track["recent"])) == 1)
            status = result["decision"] if agreed else CHECKING
            is_new = agreed and status != track["saved"]
            if is_new:
                track["saved"] = status
            people.append({**result, "number": track["number"],
                           "status": status, "is_new": is_new})
        self._tracks = [t for t in self._tracks if t["missed"] < FORGET_AFTER]
        return people


def gate_status(people):
    """One answer for the entrance: everyone in view must pass."""
    statuses = {p["status"] for p in people}
    for status in ("blocked", "check", CHECKING, "allowed"):
        if status in statuses:
            return status
    return "empty"
