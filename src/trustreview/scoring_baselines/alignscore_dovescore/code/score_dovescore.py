#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

E2 = Path(__file__).resolve().parents[1]
REPO = E2.parents[2]
LOCAL_TZ = timezone(timedelta(hours=8))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dovescore_deepseek_adapter import build_evaluator, utc_now


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs(split):
    path = E2 / "inputs" / ("e2_inputs_{}.csv".format(split))
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row_id_int"] = int(r["row_id"])
        r["label_int"] = int(r["label"])
    source_path = REPO / "Full Experiments" / "code" / "data" / "rebu_reviews" / "dataset0416_rebuttal.csv"
    with open(source_path, "r", encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    if len(raw) != 13747:
        raise ValueError("unexpected original CSV row count")
    for r in rows:
        original = raw[r["row_id_int"]]
        if int(original["label"]) != r["label_int"] or original["Paper_id"] != r["Paper_id"]:
            raise ValueError("source metadata mismatch at row_id {}".format(r["row_id_int"]))
        r["source"] = original["source"]
    return path, rows


def load_completed(path):
    done = {}
    if not path.exists():
        return done
    bad = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                bad += 1
                continue
            if rec.get("valid") is True and rec.get("row_id") is not None:
                rid = int(rec["row_id"])
                if rid in done:
                    raise ValueError("duplicate completed row_id {} in {}".format(rid, path))
                done[rid] = rec
    if bad:
        print("IGNORED_TRAILING_BAD_LINES", path.name, bad, flush=True)
    return done


def expected_successes(result):
    events = result.get("events", [])
    descriptives = result.get("descriptives", [])
    expected = Counter({"decomposer": 1, "factchecker": len(events) + len(descriptives)})
    if events and any(result.get("event_scores", [])):
        expected["sorter"] = 2
    return expected


def check_success_counts(result, calls):
    expected = expected_successes(result)
    actual = Counter(c.get("component") for c in calls if c.get("ok") is True)
    return actual == expected, dict(expected), dict(actual)


def check_sorter_attempts(result, calls):
    sorter = [c for c in calls if c.get("component") == "sorter"]
    events = result.get("events", [])
    if not events or not any(result.get("event_scores", [])):
        return len(sorter) == 0, "not_called", False
    valid_events = [e for e, ok in zip(events, result.get("event_scores", [])) if ok]
    wanted_set = sorted(valid_events)
    pos = 0
    accepted = []
    fallback_used = False
    for _ in range(2):
        got = None
        for _attempt in range(11):
            if pos >= len(sorter):
                return False, "sorter_calls_short", fallback_used
            call = sorter[pos]
            pos += 1
            parsed = call.get("parsed_events")
            if call.get("ok") is True and isinstance(parsed, list) and sorted(parsed) == wanted_set:
                got = parsed
                break
        if got is None:
            fallback_used = True
            got = list(valid_events)
        accepted.append(got)
    if pos != len(sorter):
        return False, "unexpected_extra_sorter_calls", fallback_used
    if accepted[0] != result.get("ordered_source") or accepted[1] != result.get("ordered_target"):
        return False, "final_sorter_output_mismatch", fallback_used
    if fallback_used:
        return True, "official_sorter_fallback_used", True
    return True, "sorter_attempts_replayed_to_success", False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--pass-name", choices=["primary", "repeat2"], required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--row-ids", default="")
    ap.add_argument("--out-dir", default=str(E2 / "scores" / "dovescore"))
    ap.add_argument("--key-file", default="", help="Optional path to a file outside the repository containing a DeepSeek API key. If omitted, read DEEPSEEK_API_KEY from the environment.")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    input_path, rows = load_inputs(args.split)
    by_id = {r["row_id_int"]: r for r in rows}
    if args.row_ids:
        wanted = [int(x) for x in args.row_ids.split(",") if x.strip()]
    elif args.limit:
        wanted = [r["row_id_int"] for r in rows[:args.limit]]
    else:
        wanted = [r["row_id_int"] for r in rows]
    assert len(wanted) == len(set(wanted)) and all(x in by_id for x in wanted)
    out_jsonl = out / "{}_{}.jsonl".format(args.split, args.pass_name)
    err_jsonl = out / "{}_{}_errors.jsonl".format(args.split, args.pass_name)
    meta_path = out / "{}_{}_meta.json".format(args.split, args.pass_name)
    if args.key_file:
        key = Path(args.key_file).read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        ap.error("Provide your own API key in DEEPSEEK_API_KEY or via --key-file. Do not store credentials in the repository.")
    config = {
        "split": args.split, "pass_name": args.pass_name, "model": args.model,
        "base_url": args.base_url, "thinking": "disabled via extra_body",
        "temperature": 0, "input_sha256": sha256_file(input_path),
        "requested_row_count": len(wanted), "n_expected": len(wanted),
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        for k, v in config.items():
            if old.get(k) != v:
                raise ValueError("existing run metadata mismatch: {} {} != {}".format(k, old.get(k), v))
    else:
        meta_path.write_text(json.dumps({**config, "created_at_utc": utc_now()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    done = load_completed(out_jsonl)
    todo = [by_id[i] for i in wanted if i not in done]
    print("DOVESCORE_START", json.dumps({"split": args.split, "pass": args.pass_name, "wanted": len(wanted), "already_done": len(wanted) - len(todo), "todo": len(todo), "workers": args.workers, "utc": utc_now()}, ensure_ascii=False), flush=True)
    if not todo:
        print("DOVESCORE_ALREADY_COMPLETE", flush=True)
        return

    thread_state = threading.local()

    def tools():
        if not hasattr(thread_state, "tools"):
            ev, ledger = build_evaluator(key, model=args.model, base_url=args.base_url, timeout=args.timeout, max_retries=args.max_retries)
            thread_state.tools = (ev, ledger)
        return thread_state.tools

    def work(row):
        ev, ledger = tools()
        ledger.calls.clear()
        started_utc = utc_now()
        t0 = time.perf_counter()
        rec = {"row_id": row["row_id_int"], "Paper_id": row["Paper_id"], "source": row["source"], "split": args.split, "pass_name": args.pass_name}
        result = None
        error = None
        try:
            result = ev.evaluate(row["paper_text"], row["review_text"])
        except Exception as e:
            error = type(e).__name__ + ": " + str(e)[:1000]
        finally:
            calls = [dict(x) for x in ledger.calls]
            ledger.calls.clear()
            elapsed = round(time.perf_counter() - t0, 3)
        rec["started_at_utc"] = started_utc
        rec["completed_at_utc"] = utc_now()
        rec["generated_at"] = datetime.now(LOCAL_TZ).isoformat(timespec="seconds")
        rec["elapsed_seconds"] = elapsed
        rec["result"] = result
        rec["calls"] = calls
        rec["requests"] = len(calls)
        rec["requests_failed"] = sum(1 for c in calls if not c.get("ok"))
        rec["prompt_tokens"] = sum(int((c.get("usage") or {}).get("prompt_tokens") or 0) for c in calls if c.get("ok"))
        rec["completion_tokens"] = sum(int((c.get("usage") or {}).get("completion_tokens") or 0) for c in calls if c.get("ok"))
        rec["prompt_cache_hit_tokens"] = sum(int((c.get("usage") or {}).get("prompt_cache_hit_tokens") or 0) for c in calls if c.get("ok"))
        rec["prompt_cache_miss_tokens"] = sum(int((c.get("usage") or {}).get("prompt_cache_miss_tokens") or 0) for c in calls if c.get("ok"))
        rec["returned_models"] = sorted(set(str(c.get("returned_model")) for c in calls if c.get("ok")))
        rec["reasoning_content_present"] = any(bool(c.get("reasoning_content_present")) for c in calls if c.get("ok"))
        if result is None:
            rec["valid"] = False
            rec["error"] = error
            rec["success_counts_expected"] = None
            rec["success_counts_actual"] = None
            rec["error_stage"] = "evaluation"
        else:
            ok_counts, expected, actual = check_success_counts(result, calls)
            expected_without_sorter = Counter(expected)
            expected_without_sorter.pop("sorter", None)
            actual_without_sorter = Counter(actual)
            actual_without_sorter.pop("sorter", None)
            sorter_ok, sorter_detail, sorter_fallback = check_sorter_attempts(result, calls)
            rec["success_counts_expected"] = expected
            rec["success_counts_actual"] = actual
            rec["sorter_attempt_check"] = sorter_detail
            rec["sorter_fallback_used"] = sorter_fallback
            rec["valid"] = bool(actual_without_sorter == expected_without_sorter and sorter_ok and not rec["reasoning_content_present"])
            rec["error"] = "" if rec["valid"] else ("non_sorter_success_count_mismatch" if actual_without_sorter != expected_without_sorter else (sorter_detail if not sorter_ok else "reasoning_content_present"))
        return rec

    completed = 0
    failed = 0
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(out_jsonl, "a", encoding="utf-8") as fo, open(err_jsonl, "a", encoding="utf-8") as fe:
        futs = {ex.submit(work, row): row["row_id_int"] for row in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            if rec.get("valid") is True:
                fo.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                fo.flush()
                completed += 1
            else:
                fe.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                fe.flush()
                failed += 1
            total_done = len(wanted) - len(todo) + completed + failed
            if total_done % 25 == 0 or total_done == len(wanted):
                elapsed = time.perf_counter() - t_start
                rate = (completed + failed) / elapsed if elapsed > 0 else 0
                remain = (len(todo) - completed - failed) / rate if rate > 0 else float("nan")
                print("PROGRESS", json.dumps({"done": total_done, "target": len(wanted), "ok_this_run": completed, "failed_this_run": failed, "rate_per_sec": round(rate, 3), "eta_min": round(remain / 60, 1) if rate > 0 else None}, ensure_ascii=False), flush=True)
    print("DOVESCORE_END", json.dumps({"valid": completed, "failed": failed, "existing_before": len(wanted) - len(todo), "elapsed_seconds": round(time.perf_counter() - t_start, 1), "utc": utc_now()}, ensure_ascii=False), flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
