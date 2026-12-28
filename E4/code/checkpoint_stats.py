#!/usr/bin/env python
"""Report checkpoint size, tensor keys and trainable parameter count."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = []
    for p in map(Path, args.checkpoints):
        state = torch.load(str(p), map_location="cpu")
        params = {k: int(v.numel()) for k, v in state.items() if torch.is_tensor(v)}
        rows.append({"path": str(p), "file_bytes": p.stat().st_size,
                     "num_tensors": len(params), "n_params": sum(params.values()),
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        print(p, "params", sum(params.values()), "tensors", len(params), "bytes", p.stat().st_size)
    if args.out:
        Path(args.out).write_text(json.dumps({"checkpoints": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
