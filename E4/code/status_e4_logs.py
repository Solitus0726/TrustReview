#!/usr/bin/env python
"""Print concise progress and the best validation epoch from legacy training logs."""

import re
import sys
from pathlib import Path

PAT = re.compile(rb"Epoch\s+(\d+) \| Val_Acc ([0-9.]+) \| Val_AUROC ([0-9.]+) \| Macro-F1 ([0-9.]+) \| Micro-F1 ([0-9.]+)")


def main():
    for name in sys.argv[1:]:
        p = Path(name)
        data = p.read_bytes()
        m = PAT.findall(data)
        if not m:
            print(p.name, "no_validation_lines bytes", len(data))
            continue
        rows = [(int(a), float(d), float(e)) for a, b, c, d, e in m]
        best = max(rows, key=lambda z: (z[1] + z[2]) / 2.0)
        print(p.name, "val_epochs", len(rows), "last", rows[-1], "best_epoch", best[0],
              "best_score", (best[1] + best[2]) / 2.0, "since_best", len(rows) - best[0] - 1,
              "early_stop_markers", data.count(b"Early stopping!"), "test_done", b"Testing Evaluation Metrics" in data,
              "bytes", len(data))


if __name__ == "__main__":
    main()
