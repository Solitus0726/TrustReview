#!/usr/bin/env python3
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "data/constructed_reviews.csv": "e102f33b2b5dc1108a48819dc8c55e7e40b009a97cfea6a3fb5b289a19f80bd8",
    "data/splits/e1_split.csv": "bb624008e1b6a8d1bf6d5770f2ac0010667d02f7263c2d874ce3e82338f826a9",
    "data/arm_weights/feat_all.npz": "00b688c22e82dbf703f627e4fe94d91bd94201d97a43ac195345d0837efc0b3a",
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    failed = False
    for relative, expected in EXPECTED.items():
        path = ROOT / relative
        actual = sha256(path) if path.exists() else "MISSING"
        ok = actual == expected
        print(("OK " if ok else "FAIL ") + relative + " " + actual)
        failed = failed or not ok
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
