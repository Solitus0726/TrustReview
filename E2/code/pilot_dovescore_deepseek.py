import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
E2 = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))

from dovescore_deepseek_adapter import build_evaluator, utc_now


def mean(vals):
    return float(np.mean(vals)) if vals else None


def sd(vals):
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else None


def auc_score(y, score):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pos = score[y == 1]
    neg = score[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--row-ids", default="")
    ap.add_argument("--out-dir", default=str(E2 / "results" / "dovescore_pilot"))
    ap.add_argument("--key-file", default="", help="Optional path to a file outside the repository containing a DeepSeek API key. If omitted, read DEEPSEEK_API_KEY from the environment.")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = E2 / "inputs" / "e2_inputs_validation.csv"
    frame = pd.read_csv(src, keep_default_na=False)
    if args.row_ids:
        ids = [int(x) for x in args.row_ids.split(",") if x.strip()]
        rows = frame[frame["row_id"].isin(ids)].sort_values("row_id")
        assert len(rows) == len(set(ids)), (len(rows), len(set(ids)))
    else:
        assert args.n % 2 == 0
        rng = np.random.RandomState(args.seed)
        chosen = []
        for lab in (0, 1):
            ids = np.sort(frame.loc[frame["label"] == lab, "row_id"].to_numpy())
            chosen += list(rng.choice(ids, size=args.n // 2, replace=False))
        rows = frame[frame["row_id"].isin(chosen)].sort_values("row_id")
    if args.key_file:
        key = Path(args.key_file).read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        ap.error("Provide your own API key in DEEPSEEK_API_KEY or via --key-file. Do not store credentials in the repository.")
    ev, ledger = build_evaluator(key, model=args.model, base_url=args.base_url, timeout=args.timeout)
    started = utc_now()
    records, details = [], []
    for _, r in rows.iterrows():
        before = len(ledger.calls)
        t0 = time.perf_counter()
        rec = {"row_id": int(r["row_id"]), "Paper_id": str(r["Paper_id"]), "label": int(r["label"])}
        try:
            result = ev.evaluate(str(r["paper_text"]), str(r["review_text"]))
            rec["ok"] = True
            rec["error"] = ""
            details.append({"row_id": int(r["row_id"]), "label": int(r["label"]), "result": result})
            rec.update({
                "total_score": float(result["total_score"]),
                "fake_score": 1.0 - float(result["total_score"]),
                "event_score": float(result["event_score"]),
                "order_score": float(result["order_score"]),
                "descriptive_score": float(result["descriptive_score"]),
                "n_events": len(result["events"]),
                "n_descriptives": len(result["descriptives"]),
                "n_true_events": sum(bool(x) for x in result["event_scores"]),
                "n_true_descriptives": sum(bool(x) for x in result["descriptive_scores"]),
            })
        except Exception as e:
            rec["ok"] = False
            rec["error"] = type(e).__name__ + ": " + str(e)[:500]
        rec["duration_seconds"] = round(time.perf_counter() - t0, 3)
        calls = ledger.calls[before:]
        rec["requests"] = len(calls)
        rec["requests_failed"] = sum(1 for x in calls if not x.get("ok"))
        rec["prompt_tokens"] = sum(int((x.get("usage") or {}).get("prompt_tokens") or 0) for x in calls if x.get("ok"))
        rec["completion_tokens"] = sum(int((x.get("usage") or {}).get("completion_tokens") or 0) for x in calls if x.get("ok"))
        rec["reasoning_content_present"] = any(bool(x.get("reasoning_content_present")) for x in calls)
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    finished = utc_now()
    total = ledger.summary()
    oks = [x for x in records if x.get("ok")]
    per_label = {}
    for lab in (0, 1):
        rr = [x for x in oks if x["label"] == lab]
        per_label[str(lab)] = {
            "n": len(rr),
            "mean_total_score": mean([x["total_score"] for x in rr]),
            "sd_total_score": sd([x["total_score"] for x in rr]),
            "mean_fake_score": mean([x["fake_score"] for x in rr]),
            "sd_fake_score": sd([x["fake_score"] for x in rr]),
        }
    auc = auc_score([x["label"] for x in oks], [x["fake_score"] for x in oks]) if len({x["label"] for x in oks}) == 2 else None
    summary = {
        "status": "engineering_pilot_only_not_formal_result",
        "started_utc": started,
        "finished_utc": finished,
        "selection": {"source": "E2_inputs_validation_only", "n_requested": len(rows),
                      "method": "explicit row ids" if args.row_ids else "stratified random by label, numpy RandomState seed",
                      "seed": args.seed if not args.row_ids else None,
                      "row_ids": [int(x) for x in rows["row_id"]]},
        "api_base_url": args.base_url,
        "requested_model": args.model,
        "documented_serving_version_as_of_2026_12_16": "DeepSeek-V4.1-Flash-1214",
        "thinking": "disabled via extra_body on every parse call",
        "temperature_requested": 0,
        "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "n_rows": len(rows),
        "n_ok": len(oks),
        "n_failed": len(records) - len(oks),
        "failed_row_ids": [x["row_id"] for x in records if not x.get("ok")],
        "per_label": per_label,
        "pilot_auroc_fake_score": auc,
        "pilot_definition": "fake_score=1-total_score, exploratory only, not the locked threshold or formal E2 metric",
        "api_ledger": total,
        "estimated_cost_peak_rmb_at_official_2026_12_16_price": (
            total.get("prompt_cache_hit_tokens", 0) * 0.04 / 1e6
            + total.get("prompt_cache_miss_tokens", 0) * 2.0 / 1e6
            + total.get("completion_tokens", 0) * 8.0 / 1e6
        ),
        "rows": records,
    }
    (out / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(out / "pilot_rows.csv", index=False, encoding="utf-8")
    (out / "pilot_details.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "pilot_calls.jsonl").open("w", encoding="utf-8") as f:
        for x in ledger.calls:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("SUMMARY " + json.dumps({k: summary[k] for k in ["n_rows", "n_ok", "n_failed", "per_label", "pilot_auroc_fake_score", "api_ledger", "estimated_cost_peak_rmb_at_official_2026_12_16_price"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
