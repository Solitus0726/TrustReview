#!/usr/bin/env python3
# Symmetric binary classification over the four source types: each subtype against all reviews with the opposite label.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
E6_DIR = CODE_DIR.parent
RESULTS = E6_DIR / "results"
sys.path.insert(0, str(CODE_DIR))
import evaluate_e6_breakdown as e6


def collect_seed(record, positive, mask):
    return e6.observed_binary(
        positive[mask].astype(np.int64), record["pred"][mask], record["score"][mask]
    )


def main():
    manifest = pd.read_csv(e6.MANIFEST)
    weights = np.load(e6.WEIGHTS)["weights"]
    records = [
        r
        for r in e6.load_records(manifest, weights)
        if r["model_id"] == "m4_2t" and r["seed"] < 5
    ]
    assert len(records) == 5
    types = manifest["type_name"].to_numpy()
    is_fake = np.isin(types, ["LLM-fake", "Spliced"])
    is_true = ~is_fake
    cases = {
        "Human-real": (is_fake, is_fake | (types == "Human-real")),
        "LLM-real": (is_fake, is_fake | (types == "LLM-real")),
        "LLM-fake": (types == "LLM-fake", (types == "LLM-fake") | is_true),
        "Spliced": (types == "Spliced", (types == "Spliced") | is_true),
    }
    per_seed = []
    summary = []
    for source, (positive, mask) in cases.items():
        seeds = []
        boots = []
        for record in records:
            seeded = collect_seed(record, positive, mask)
            seeds.append(seeded)
            boots.append(e6.boot_binary(
                positive[mask].astype(np.int64), record["pred"][mask], record["score"][mask], weights[:, mask]
            ))
            row = {"source_type": source, "seed": record["seed"], "n_pos": int(positive[mask].sum()),
                   "n_neg": int((~positive[mask]).sum())}
            row.update({k: seeded[k] for k in ["tp", "fn", "fp", "tn", "macro_f1", "accuracy", "auroc"]})
            per_seed.append(row)
        out = {"source_type": source, "n_pos": int(positive[mask].sum()), "n_neg": int((~positive[mask]).sum())}
        for metric in ["macro_f1", "accuracy", "auroc"]:
            vals = np.array([x[metric] for x in seeds])
            reps = np.mean([b[metric].astype(float) for b in boots], axis=0)
            lo, hi = np.quantile(reps, [0.025, 0.975])
            out.update({f"{metric}_mean": vals.mean(), f"{metric}_sample_std": vals.std(ddof=1),
                        f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})
        summary.append(out)
    pd.DataFrame(summary).to_csv(RESULTS / "E6_symmetric_source_summary.csv", index=False)
    pd.DataFrame(per_seed).to_csv(RESULTS / "E6_symmetric_source_per_seed.csv", index=False)


if __name__ == "__main__":
    main()
