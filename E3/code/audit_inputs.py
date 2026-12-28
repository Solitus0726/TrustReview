#!/usr/bin/env python3
import csv
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc


def stats(x):
    a = np.asarray(x, dtype=np.float64)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.quantile(a, .9)), "p95": float(np.quantile(a, .95)), "p99": float(np.quantile(a, .99)), "max": float(a.max()), "min": float(a.min())}


def main():
    from transformers import AutoTokenizer
    c = bc.read_json(E3_ROOT / "configs" / "cosine.json")
    n = bc.read_json(E3_ROOT / "configs" / "nli.json")
    tmin = AutoTokenizer.from_pretrained(str(E3_ROOT / c["model_dir_relpath"]), local_files_only=True)
    tnli = AutoTokenizer.from_pretrained(str(E3_ROOT / n["model_dir_relpath"]), local_files_only=True)
    rows = []
    for split in ("validation", "test"):
        ins = bc.load_inputs(split)
        reviews = [r["review_text"] for r in ins]; papers = [r["paper_text"] for r in ins]
        rmin = [len(tmin(x, add_special_tokens=True, truncation=False)["input_ids"]) for x in reviews]
        pmin = [len(tmin(x, add_special_tokens=True, truncation=False)["input_ids"]) for x in papers]
        # Use content tokens plus the known 2/3 special tokens, already verified by tokenizer API.
        rnli = [len(tnli(x, add_special_tokens=False)["input_ids"]) for x in reviews]
        pnli = [len(tnli(x, add_special_tokens=False)["input_ids"]) for x in papers]
        npair = [a + b + int(tnli.num_special_tokens_to_add(pair=True)) for a, b in zip(pnli, rnli)]
        for name, unit, vals, limit in [
            ("all-MiniLM-L6-v2", "review tokens", rmin, 256), ("all-MiniLM-L6-v2", "paper tokens", pmin, 256),
            ("cross-encoder/nli-deberta-v3-base", "pair tokens", npair, 512)]:
            s = stats(vals); over = int(sum(v > limit for v in vals))
            rows.append({"model_or_pair": name, "unit": unit, "split": split, "limit": limit, **{k: s[k] for k in ("n", "min", "mean", "median", "p90", "p95", "p99", "max")}, "n_over_limit": over, "pct_over_limit": 100.0 * over / len(vals)})
        cwin_r = [len(bc.window_starts(max(1, x - 2), c["full_content_capacity"], c["full_step"])) for x in rmin]
        cwin_p = [len(bc.window_starts(max(1, x - 2), c["full_content_capacity"], c["full_step"])) for x in pmin]
        print(split, "MiniLM review wrtn", stats(cwin_r), "paper wrtn", stats(cwin_p), "NLI pair over", sum(v > 512 for v in npair), "MiniLM review over", sum(v > 256 for v in rmin), "paper over", sum(v > 256 for v in pmin), flush=True)
    bc.write_csv(E3_ROOT / "results" / "input_length_audit.csv", ["model_or_pair", "unit", "split", "limit", "n", "min", "mean", "median", "p90", "p95", "p99", "max", "n_over_limit", "pct_over_limit"], rows)
    print("E3_INPUT_AUDIT_OK")


if __name__ == "__main__":
    main()
