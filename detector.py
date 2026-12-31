"""Find each worker in a photo and decide whether they wear a safety helmet.

Two pretrained models run locally:
  1. a detector finds people and heads
  2. a classifier looks at each head and scores "wearing a safety helmet"

The input format and matching rules are based on the model's published contract:
https://huggingface.co/infra-intelligence/ppe-rfdetr-small (Apache-2.0)
"""

from pathlib import Path

import numpy as np
from PIL import Image

MODELS_DIR = Path(__file__).parent / "models"

PERSON, HEAD = 0, 1
PERSON_MIN = 0.4
HEAD_MIN = 0.3
LONE_HEAD_MIN = 0.5       # a head with no body in view, such as a close-up
HELMET_YES = 0.7          # at or above: helmet on
HELMET_NO = 0.5           # below: no helmet. In between: a person must check

ALLOWED, BLOCKED, CHECK = "allowed", "blocked", "check"


def decide(helmet_score):
    """Turn a helmet score (or None when no head is visible) into a decision."""
    if helmet_score is None:
        return CHECK
    if helmet_score >= HELMET_YES:
        return ALLOWED
    if helmet_score < HELMET_NO:
        return BLOCKED
    return CHECK


def _overlap(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    shared = w * h
    return shared / (area(a) + area(b) - shared + 1e-9)


def _head_belongs(head, person):
    """True if the head's centre is in the top 35% of the person's box."""
    x1, y1, x2, y2 = person
    pad_x, pad_y = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    return (x1 - pad_x <= cx <= x2 + pad_x
            and y1 - pad_y <= cy <= y1 + 0.35 * (y2 - y1))


def match_workers(people, heads):
    """
    Pair people with heads. Both are lists of (box, score).

    Returns a list of (person_box or None, head_box or None), left to right.
    """
    unique = []
    for box, score in sorted(heads, key=lambda h: -h[1]):
        if all(_overlap(box, kept) <= 0.5 for kept, _ in unique):
            unique.append((box, score))

    workers = []
    # Tallest first, so someone in front is not given the head of someone behind.
    for person, _ in sorted(people, key=lambda p: p[0][1] - p[0][3]):
        match = next((h for h in unique if _head_belongs(h[0], person)), None)
        if match:
            unique.remove(match)
            workers.append((person, match[0]))
        else:
            # No head found. Do not guess: a supervisor must check.
            workers.append((person, None))
    workers += [(None, box) for box, score in unique if score >= LONE_HEAD_MIN]
    return sorted(workers, key=lambda w: (w[0] or w[1])[0])


def _crop_head(image, box):
    side = max(box[2] - box[0], box[3] - box[1]) * 1.3
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    area = tuple(int(v) for v in
                 (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
    return image.crop(area).resize((224, 224), Image.Resampling.BICUBIC)


class HelmetDetector:
    def __init__(self, models_dir=MODELS_DIR):
        import onnxruntime as ort

        def load(name):
            path = Path(models_dir) / name
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing model {path.name}. Run: python download_models.py")
            return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        self._detector = load("ppe_rfdetr_small_v1.onnx")
        self._classifier = load("ppe_head_cls_v1.onnx")

    def _find(self, image):
        width, height = image.size
        # The model expects a plain bilinear stretch to 512x512. Image.resize
        # would add smoothing when shrinking, so use an affine transform.
        square = image.transform(
            (512, 512), Image.Transform.AFFINE,
            (width / 512, 0, 0, 0, height / 512, 0), Image.Resampling.BILINEAR)
        pixels = np.asarray(square, dtype=np.float32).transpose(2, 0, 1)[None]
        rows = self._detector.run(["dets6"], {"image": pixels})[0][0]
        people, heads = [], []
        for x1, y1, x2, y2, score, kind in rows.tolist():
            item = ((x1 * width, y1 * height, x2 * width, y2 * height), score)
            if round(kind) == PERSON and score >= PERSON_MIN:
                people.append(item)
            elif round(kind) == HEAD and score >= HEAD_MIN:
                heads.append(item)
        return people, heads

    def _helmet_score(self, image, head):
        crop = np.asarray(_crop_head(image, head), dtype=np.float32)
        result = self._classifier.run(
            ["p_helmet"], {"image": crop.transpose(2, 0, 1)[None]})
        return float(np.ravel(result[0])[0])

    def check(self, image):
        """Return one {"box", "head", "score", "decision"} per worker."""
        results = []
        for person, head in match_workers(*self._find(image)):
            score = self._helmet_score(image, head) if head else None
            results.append({"box": person or head, "head": head,
                            "score": score, "decision": decide(score)})
        return results
