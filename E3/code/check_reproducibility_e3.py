#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

import numpy as np

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc

FAMILIES = {"cosine": ["cosine_single", "cosine_full"], "nli": ["nli_single", "nli_sentence"]}
METRICS = ["macro_f1", "accuracy", "auroc"]


def read(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return sorted(list(csv.DictReader(f)), key=lambda r: int(r["row_id"]))


def main():
    lock = bc.read_json(E3_ROOT / "results" / "thresholds_lock.json")
    names = {"cosine_single": "Cosine-single-window", "cosine_full": "Cosine-full", "nli_single": "NLI-single-window", "nli_sentence": "NLI-sentence-mean"}
    out = {}
    for fam, variants in FAMILIES.items():
        famout = {"note": "second independent process; identical input order and fixed thresholds; second pass never replaces primary result", "variants": {}}
        for stem in variants:
            name = names[stem]
            t = float(lock["methods"][name]["threshold"])
            famout["variants"][name] = {}
            for split in ("validation", "test"):
                a = read(E3_ROOT / "scores" / f"{stem}_{split}.csv")
                b = read(E3_ROOT / "scores" / f"{stem}_{split}_repeat2.csv")
                if [r["row_id"] for r in a] != [r["row_id"] for r in b]:
                    raise ValueError("repeat row id mismatch")
                labels = [r["label"] for r in bc.load_inputs(split)]
                sa = np.asarray([float(r["fake_score"]) for r in a], dtype=np.float64)
                sb = np.asarray([float(r["fake_score"]) for r in b], dtype=np.float64)
                pa = (sa >= t).astype(int); pb = (sb >= t).astype(int)
                ma = bc.metrics_at_threshold(labels, sa, t); mb = bc.metrics_at_threshold(labels, sb, t)
                diffs = np.abs(sa - sb)
                famout["variants"][name][split] = {
                    "n": len(a), "max_abs_fake_score_diff": float(diffs.max()), "n_fake_score_diff_gt_1e-6": int(np.sum(diffs > 1e-6)), "prediction_flips_at_locked_threshold": int(np.sum(pa != pb)),
                    "metrics_first": {k: float(ma[k]) for k in METRICS}, "metrics_repeat2": {k: float(mb[k]) for k in METRICS}, "metrics_equal_exact": all(ma[k] == mb[k] for k in METRICS), "max_abs_metric_diff": float(max(abs(ma[k] - mb[k]) for k in METRICS)),
                }
                print("REPRO", name, split, famout["variants"][name][split], flush=True)
        out[fam] = famout
        bc.write_json(E3_ROOT / "results" / f"reproducibility_{fam}.json", {**famout, "input_manifest_sha256": bc.sha256_file(E3_ROOT / "results" / "input_manifest.json")})
    # AlignScore evidence is cited from E2, not rerun in E3.
    alc = bc.read_json(bc.E2_ROOT / "results" / "reproducibility_alignscore.json")
    out["alignscore"] = {"reused_from": "E2/results/reproducibility_alignscore.json", "sha256": bc.sha256_file(bc.E2_ROOT / "results" / "reproducibility_alignscore.json"), "content": alc}
    bc.write_json(E3_ROOT / "results" / "E3_reproducibility_summary.json", out)
    print("E3_REPRODUCIBILITY_OK", flush=True)


if __name__ == "__main__":
    main()
