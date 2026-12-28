#!/usr/bin/env python3
"""Run all 20 priority baseline jobs sequentially, each in its own process."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", choices=["fame", "dmgi", "gcn", "gat"], default=["fame", "dmgi", "gcn", "gat"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--graph-dir", default="/workspace/trustreview/src/trustreview/training/reviewcritique/data/graphs/fixed/B")
    ap.add_argument("--runs-root", default=str(Path(__file__).resolve().parents[1] / "runs"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if any(seed not in (0, 1, 2, 3, 4) for seed in args.seeds):
        raise SystemExit("E10 priority seeds are exactly 0..4")
    runner = Path(__file__).with_name("run_e10_baseline.py")
    for method in args.methods:
        for seed in args.seeds:
            cmd = [
                sys.executable, str(runner),
                "--method", method, "--seed", str(seed),
                "--graph-dir", args.graph_dir, "--runs-root", args.runs_root,
                "--device", args.device,
            ]
            print("RUN", " ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)
    print("E10_PRIORITY_QUEUE_DONE", flush=True)


if __name__ == "__main__":
    main()
