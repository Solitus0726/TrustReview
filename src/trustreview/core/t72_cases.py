# T7.2 qualitative case candidate pool extraction: per-row scores of M4 (run 18, seed 3) on the test set plus paper/review text
# Output JSON back to local, for manual/audit review of which claim does not match which part of the paper
# Usage: python t72_cases.py --run_dir <run directory> --out <json> [--per_cell N]

import argparse
import json
import os

import numpy as np
import pandas as pd

CSV = os.path.expanduser("~/trustreview/proj/data/rebu_reviews/dataset0416_rebuttal.csv")


def trim(s, n):
    s = "" if s is None else str(s)
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " …"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_cell", type=int, default=6)
    ap.add_argument("--text_cap", type=int, default=2600)
    a = ap.parse_args()

    df = pd.read_csv(CSV)
    d = np.load(os.path.join(a.run_dir, "test_predictions.npz"))
    node_id, prob, label = d["node_id"], d["prob"][:, 1], d["label"]
    print("test nodes", len(node_id), "target_ntype", d["target_ntype"])

    # Invariant: reviewer node index == CSV row number (P6 verified row_id == arange)
    assert node_id.max() < len(df), 'node_id out of range, row-number mapping does not hold'
    sub = df.iloc[node_id].copy()
    sub["prob_fake"] = prob
    sub["y"] = label
    # Check bit by bit against the label in the CSV to confirm the mapping is correct
    mism = int((sub["label"].values != label).sum())
    print('number of label vs CSV mismatches =', mism)
    assert mism == 0, 'line number mapping does not match CSV labels, stopping'

    pool = []
    for src in ["LLM", "concatenate", "original_review"]:
        for y in [1, 0]:
            m = sub[(sub["source"] == src) & (sub["y"] == y)].sort_values("prob_fake", ascending=False)
            if src == "original_review" and y == 1:
                continue  # The original review has no fake label
            head = m.head(a.per_cell)
            tail = m.tail(a.per_cell)
            sel = pd.concat([head, tail]).drop_duplicates(subset=["Paper_id", "review"])
            for _, r in sel.iterrows():
                pool.append({
                    "row_id": int(r.name),
                    "paper_id": str(r["Paper_id"]),
                    "source": str(r["source"]),
                    "y_true": int(r["y"]),
                    "prob_fake": round(float(r["prob_fake"]), 4),
                    "file_source": str(r.get("file_source", "")),
                    "title": trim(r["title"], 300),
                    "abstract": trim(r["abstract"], 1400),
                    "review": trim(r["review"], a.text_cap),
                })
    out = {"run_dir": a.run_dir, "csv": CSV, "n_pool": len(pool), "pool": pool}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('Write out', a.out, len(pool), 'candidates')
    from collections import Counter
    print(Counter((p["source"], p["y_true"]) for p in pool))


if __name__ == "__main__":
    main()
