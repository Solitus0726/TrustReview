# T2.4 noise floor and equivalence bound recheck (added to the experiment plan 2026-09-20, must be run before looking at any between-arm comparison):
# Use multi-seed results of one arm from the main config itself to compute the seed standard deviation of Acc / AUROC / Macro-F1, and compare with the historical estimate used in plan §6.4/§1.4
# (Acc 0.0067, AUROC 0.0092, from 7 historical repeats of the same config); if the measured value exceeds 1.5 times the historical estimate, update the noise floor
# Against the ±0.01 equivalence bound (or increase the seed count), and record the revision as made "after seeing the M0 seed variance and before any arm comparison".
# Usage (server, working dir ~/trustreview/proj):
#   python noise_floor.py --index ~/trustreview/results/run_index.tsv --arm M0 --out ~/trustreview/results/t24_noise_floor.json

import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np

HIST = {"acc": 0.0067, "auroc": 0.0092}   # Scheme §1.4: sample standard deviation (ddof=1) of the 7 historical repeats
EQUIV_BOUND = 0.01
RATIO_TRIGGER = 1.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help='run summary TSV produced by index_runs.py')
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--arm", default="M0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = []
    with open(args.index, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r.get("dataset") or "").strip() != args.dataset:
                continue
            if (r.get("arm") or "").strip() != args.arm:
                continue
            if (r.get("status") or "").strip() != "done":
                continue
            try:
                rows.append({"dir": r["dir"], "seed": int(r["seed"]),
                             "acc": float(r["acc"]), "auroc": float(r["auroc"]),
                             "macro_f1": float(r["macro_f1"]) if r.get("macro_f1") else None,
                             "epochs": r.get("epochs")})
            except (TypeError, ValueError):
                continue
    rows.sort(key=lambda x: x["seed"])
    if len(rows) < 3:
        raise SystemExit('Only %d usable %s/%s runs, insufficient to estimate the noise floor' % (args.dataset, args.arm, len(rows)))

    print('Arm %s (%s) has %d usable runs, seed = %s' % (args.arm, args.dataset, len(rows),
                                                 ",".join(str(r["seed"]) for r in rows)))
    out = {"created_at": datetime.now().isoformat(timespec="seconds"),
           "dataset": args.dataset, "arm": args.arm, "n_seeds": len(rows),
           "seeds": [r["seed"] for r in rows], "runs": rows,
           "historical_estimate": HIST, "equiv_bound": EQUIV_BOUND,
           "trigger_ratio": RATIO_TRIGGER}
    verdict = {}
    for key in ("acc", "auroc", "macro_f1"):
        vals = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
        if len(vals) < 3:
            continue
        sd1 = float(vals.std(ddof=1))
        sd0 = float(vals.std(ddof=0))
        mean = float(vals.mean())
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        rec = {"mean": mean, "median": med, "iqr": iqr, "sd_ddof1": sd1, "sd_ddof0": sd0,
               "min": float(vals.min()), "max": float(vals.max())}
        if key in HIST:
            ratio = sd1 / HIST[key]
            rec["historical_sd"] = HIST[key]
            rec["ratio_vs_historical"] = ratio
            rec["exceeds_trigger"] = bool(ratio > RATIO_TRIGGER)
        out[key] = rec
        print('  %-9s mean %.4f median %.4f IQR %.4f | sample std %.4f (ddof=0 %.4f) | range %.4f'
              % (key, mean, med, iqr, sd1, sd0, rec["max"] - rec["min"]))
        if key in HIST:
            print('            multiple of the historical estimate %.4f: %.2f → %s'
                  % (HIST[key], rec["ratio_vs_historical"],
                     '**Exceeds the 1.5× trigger line**' if rec["exceeds_trigger"] else 'Did not exceed trigger line'))

    need = any(out[k].get("exceeds_trigger") for k in ("acc", "auroc") if k in out)
    # Suggested equivalent bound: take the larger of 1.5x the measured std and the bound for the historical value (0.01), rounded up to 0.005
    suggested = {}
    for key, bound_key in (("acc", "acc"), ("auroc", "auroc")):
        if key in out:
            s = out[key]["sd_ddof1"]
            cand = max(EQUIV_BOUND, 1.5 * s)
            suggested[key] = float(np.ceil(cand / 0.005) * 0.005)
    out["verdict"] = {
        "exceeds_trigger": need,
        "suggested_equiv_bound_from_acc": suggested.get("acc"),
        "suggested_equiv_bound_from_auroc": suggested.get("auroc"),
        "note": ('Measured seed standard deviation exceeds the historical estimate by 1.5× → update noise floor and equivalence bound per plan §6.4/§1.4 (recorded as'
                 'Revision made after seeing the seed variance of %s and before any between-arm comparison)' % args.arm) if need else
                ('Measured seed standard deviation is comparable to the historical estimate (not exceeding 1.5×) → noise floor and ±0.01 equivalence bound remain unchanged,'
                 'Record as review passed'),
    }
    print('Verdict: %s' % out["verdict"]["note"])
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print('Write out %s' % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
