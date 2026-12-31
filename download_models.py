"""Download the two pretrained model files (about 209 MB) and verify them.

Source: https://huggingface.co/infra-intelligence/ppe-rfdetr-small (Apache-2.0)
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

REVISION = "9e01a6f2b8d434df6ca9c664711eb0d07e18c076"
BASE = f"https://huggingface.co/infra-intelligence/ppe-rfdetr-small/resolve/{REVISION}"
MODELS_DIR = Path(__file__).parent / "models"
FILES = {
    "ppe_rfdetr_small_v1.onnx":
        "bda7b9bc61290d315ad37fb272e50b0c97d37cd678b6083a77fa662f3ab45670",
    "ppe_head_cls_v1.onnx":
        "a741e51e698a02d1611cd86bf7cbc0badc1784e0ac607791f124c5d203048c38",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        target = MODELS_DIR / name
        if target.exists() and sha256(target) == expected:
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: downloading...")
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(f"{BASE}/{name}", partial)
        if sha256(partial) != expected:
            partial.unlink()
            sys.exit(f"{name}: checksum mismatch, file removed")
        partial.replace(target)
        print(f"{name}: done")


if __name__ == "__main__":
    main()
