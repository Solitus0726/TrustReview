#!/usr/bin/env python3
# Build the 40 original-dataset E10 jobs ordered by expected cost.
import argparse
import json
from pathlib import Path


SEEDS = list(range(5))
METHOD_ORDER = ["dmgi", "mecch", "gat", "dcmgnn", "bphgnn", "sbert", "gcn", "fame"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/baselines/trainable/original")
    args = ap.parse_args()
    jobs = []
    for method in METHOD_ORDER:
        for seed in SEEDS:
            jobs.append({"job_id": f"{method}_seed{seed}", "method": method, "seed": seed})
    assert len(jobs) == 40 and len({j["job_id"] for j in jobs}) == 40
    out = Path(args.root) / "queue" / "e10_original_jobs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E10_ORIGINAL_JOBS", len(jobs), out)


if __name__ == "__main__":
    main()
