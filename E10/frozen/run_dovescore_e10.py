#!/usr/bin/env python3
# E10 adapter: reuse E2 DoveScore scoring with E8-B target inputs.
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "E2" / "code"))
import score_dovescore as sd


def load_inputs(split):
    path = ROOT / "input" / "e8b_{}.csv".format(split)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row_id_int"] = int(r["row_id"])
        r["label_int"] = int(r["label"])
        r["source"] = "E8B_target_reviewcritique"
    return path, rows


sd.load_inputs = load_inputs


if __name__ == "__main__":
    sd.main()
