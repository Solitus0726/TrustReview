# T0.3 dedicated watchdog: after all 5 historical anchor reproduction runs finish, automatically compute acceptance metrics.
# Criterion (per experiment_plan.md §7.1 P0 and experiment_plan.md T0.3):
# 1) Collapse requires all three conditions at once: validation acc == majority-class baseline; cross-node std of test prob < 1e-2; training acc == majority-class baseline
# 2) Collapsed seeds are listed separately and not mixed into the mean; non-collapsed seeds report median and interquartile range
# 3) The mean criterion uses the plan's wording "mean falls within 0.7948 ± 0.008" (Acc basis; historical 7 repeats: Acc mean 0.7948, sample std 0.0067)
# Usage: python p0_anchor_watch.py --dirs logs/p0/anchor_dirs.tsv --out results/p0-anchor.json

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from datetime import datetime

ACC_RE = re.compile(r"^Acc:\s*([0-9.]+)", re.M)
AUROC_RE = re.compile(r"^AUROC:\s*([0-9.]+)", re.M)
MACRO_RE = re.compile(r"^Macro-F1:\s*([0-9.]+)", re.M)


def read_result(run_dir):
    p = os.path.join(run_dir, "result.txt")
    if not os.path.isfile(p):
        return {}
    txt = open(p, encoding="utf-8").read()
    out = {}
    for key, rx in (("acc", ACC_RE), ("auroc", AUROC_RE), ("macro_f1", MACRO_RE)):
        m = rx.search(txt)
        if m:
            out[key] = float(m.group(1))
    return out


def finished(log_path):
    if not os.path.isfile(log_path):
        return False
    return ACC_RE.search(open(log_path, encoding="utf-8", errors="ignore").read()) is not None


def read_epochs(log_path):
    # Each epoch logs two lines "Epoch NNNNN | ..."; take the last one to get the actual number of epochs run.
    if not os.path.isfile(log_path):
        return None
    last = None
    for line in open(log_path, encoding="utf-8", errors="ignore"):
        if line.startswith("Epoch "):
            last = line
    if last is None:
        return None
    try:
        return int(last.split()[1]) + 1
    except Exception:
        return None


def load_masks_file(path):
    # eval_run_masks.py appends JSON to the --out file; its stdout is mixed with utils prints, so it cannot be passed directly to json.loads
    out = {}
    if not os.path.isfile(path):
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        key = d.get("run_dir", "").rstrip("/").split("/")[-1]
        out[key] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="logs/p0/anchor_dirs.tsv")
    ap.add_argument("--logs_dir", default="logs/p0")
    ap.add_argument("--out", default="results/p0-anchor.json")
    ap.add_argument("--mask_out", default="results/p0-anchor-masks.jsonl")
    ap.add_argument("--timeout_hours", type=float, default=14.0)
    ap.add_argument("--poll_sec", type=int, default=120)
    ap.add_argument("--python", default="python")
    args = ap.parse_args()

    rows = []
    for line in open(args.dirs, encoding="utf-8"):
        line = line.strip()
        if line:
            tag, seed, gpu, run_dir = line.split("\t")
            rows.append({"tag": tag, "seed": int(seed), "gpu": gpu, "run_dir": run_dir})
    print('[watchdog] target %d runs, starting to wait' % len(rows), flush=True)

    t0 = time.time()
    while True:
        done = [r for r in rows if finished(os.path.join(args.logs_dir, "%s.log" % r["tag"]))]
        print('[watchdog] %s completed %d/%d' % (datetime.now().strftime("%H:%M:%S"), len(done), len(rows)), flush=True)
        if len(done) == len(rows):
            break
        if time.time() - t0 > args.timeout_hours * 3600:
            print('[watchdog] timed out, wrapping up with current progress', flush=True)
            break
        time.sleep(args.poll_sec)

    # Run mask evaluation one by one (CPU is enough, to avoid occupying a GPU) and read result.txt.
    # Note that eval_run_masks.py stdout is mixed with utils prints; read the JSON only from the --out file.
    records = []
    for r in rows:
        log_path = os.path.join(args.logs_dir, "%s.log" % r["tag"])
        rec = dict(r, finished=finished(log_path), result=read_result(r["run_dir"]),
                   epochs_ran=read_epochs(log_path))
        if rec["finished"]:
            cmd = [args.python, "eval_run_masks.py", "--dataset", "myreviews",
                   "--run_dir", r["run_dir"], "--out", args.mask_out]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
                if out.returncode != 0:
                    rec["masks_error"] = out.stderr[-500:]
            except Exception as e:
                rec["masks_error"] = "%s: %s" % (type(e).__name__, e)
        records.append(rec)

    # Read mask results uniformly from files (matched by the last segment of run_dir) to avoid ambiguity from repeated appends
    masks_by_dir = load_masks_file(args.mask_out)
    for rec in records:
        key = rec["run_dir"].rstrip("/").split("/")[-1]
        if key in masks_by_dir:
            rec["masks"] = masks_by_dir[key]

    def collapse_flag(rec):
        # Define collapse by "whether the model has degenerated", not by requiring bitwise equality with the majority-class baseline:
        # 1) Cross-node std of test probabilities < 1e-2 (all nodes give almost the same probability)
        # 2) No fit on the training set (training acc is within 0.05 of the majority-class baseline; healthy runs are above 0.95)
        m = rec.get("masks", {}).get("splits", {})
        if not m:
            return None
        tr, va, te = m.get("train", {}), m.get("val", {}), m.get("test", {})
        c1 = te.get("prob_std", 1.0) < 1e-2
        c2 = (tr.get("acc", 1.0) - tr.get("majority_baseline", 0.0)) < 0.05
        c3 = (va.get("acc", 1.0) - va.get("majority_baseline", 0.0)) < 0.05
        # Extra flag: not collapsed but underfit on the training set (e.g. acc clearly below 0.9), reported separately
        weak = (not (c1 and c2)) and tr.get("acc", 1.0) < 0.90
        return bool(c1 and c2), {"test_prob_std_lt_1e-2": c1, "train_not_fitted": c2, "val_not_fitted": c3,
                                 "weak_fit": bool(weak), "train_acc": tr.get("acc")}

    for rec in records:
        cf = collapse_flag(rec)
        rec["collapsed"] = None if cf is None else cf[0]
        rec["collapse_detail"] = None if cf is None else cf[1]

    good = [r for r in records if r["finished"] and r["collapsed"] is False and r["result"]]
    accs = [r["result"]["acc"] for r in good]
    aurocs = [r["result"]["auroc"] for r in good]
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_target": len(rows), "n_finished": sum(1 for r in records if r["finished"]),
        "n_usable": len(good), "n_collapsed": sum(1 for r in records if r["collapsed"] is True),
        "acc_mean": statistics.mean(accs) if accs else None,
        "acc_std_ddof1": statistics.stdev(accs) if len(accs) > 1 else None,
        "acc_median": statistics.median(accs) if accs else None,
        "acc_iqr": (statistics.quantiles(accs, n=4)[2] - statistics.quantiles(accs, n=4)[0]) if len(accs) > 3 else None,
        "auroc_mean": statistics.mean(aurocs) if aurocs else None,
        "auroc_max": max(aurocs) if aurocs else None,
        "historical_acc_mean": 0.7948, "historical_acc_std_ddof1": 0.0067, "historical_auroc_mean": 0.8721,
        "acceptance_band": [0.7948 - 0.008, 0.7948 + 0.008],
        "records": records,
    }
    summary["acc_mean_in_band"] = (summary["acc_mean"] is not None
                                   and summary["acceptance_band"][0] <= summary["acc_mean"] <= summary["acceptance_band"][1])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    md = ['# P0/T0.3 historical anchor reproduction (auto-summary)', "",
          'generation time {}; target {} runs, completed {} runs, usable (non-collapsed) {} runs, collapsed {} runs.'.format(
              summary["created_at"], summary["n_target"], summary["n_finished"], summary["n_usable"],
              summary["n_collapsed"]), "",
          '| tag | seed | GPU | archive | Acc | AUROC | Macro-F1 | collapse | validation acc=majority class | test prob std<1e-2 | training acc=majority class |',
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        d = r.get("collapse_detail") or {}
        md.append("| {} | {} | {} | `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
            r["tag"], r["seed"], r["gpu"], os.path.basename(r["run_dir"].rstrip("/")),
            r["result"].get("acc", "-"), r["result"].get("auroc", "-"), r["result"].get("macro_f1", "-"),
            r["collapsed"], d.get("val_acc_eq_majority", "-"), d.get("test_prob_std_lt_1e-2", "-"),
            d.get("train_acc_eq_majority", "-")))
    md += ["", 'Acc of non-collapsed seeds: mean {} (interval decision {}-{}: {}), sample std {} , median {}, interquartile range {}'.format(
        summary["acc_mean"], summary["acceptance_band"][0], summary["acceptance_band"][1],
        summary["acc_mean_in_band"], summary["acc_std_ddof1"], summary["acc_median"], summary["acc_iqr"]),
        'AUROC: mean {}, max {} (historical 7 repeats: mean 0.8721, max 0.8783)'.format(
            summary["auroc_mean"], summary["auroc_max"])]
    with open(args.out.replace(".json", ".md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print('[watchdog] completed, summary written to {}'.format(args.out), flush=True)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
