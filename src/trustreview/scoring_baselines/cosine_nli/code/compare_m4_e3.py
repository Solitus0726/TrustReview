#!/usr/bin/env python3
# Unified confirmatory M4-vs-E3 comparison: five paths x three metrics, Holm m=15.
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

E3_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = E3_ROOT.parent
sys.path.insert(0, str(PAPER_ROOT))
import baseline_common as bc

METRICS = ["macro_f1", "accuracy", "auroc"]
M4_THRESHOLD = 0.5
M4_SEEDS = list(range(10))
# The primary order is the main-table order followed by the official single-window references.
ORDER = ["Cosine-full", "NLI-sentence-mean", "AlignScore-large", "Cosine-single-window", "NLI-single-window"]
SLUG = {"Cosine-full": "cosine_full", "NLI-sentence-mean": "nli_sentence", "AlignScore-large": "alignscore", "Cosine-single-window": "cosine_single", "NLI-single-window": "nli_single"}
ROLE = {"Cosine-full": 'Main protocol', "NLI-sentence-mean": 'Main protocol', "AlignScore-large": 'Main protocol', "Cosine-single-window": 'Official default reference', "NLI-single-window": 'Official default reference'}
FAMILY = {"Cosine-full": "cosine", "NLI-sentence-mean": "nli", "AlignScore-large": "alignscore", "Cosine-single-window": "cosine", "NLI-single-window": "nli"}


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def verdict_path(delta, lo, hi, p_holm):
    if lo > bc.BOOTSTRAP_OFFSET and p_holm < 0.05:
        return 'M4 superior'
    if hi < -bc.BOOTSTRAP_OFFSET and p_holm < 0.05:
        return 'Baseline superior'
    if lo > -bc.BOOTSTRAP_OFFSET and hi < bc.BOOTSTRAP_OFFSET:
        return 'equivalent'
    return 'Uncertain'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m4-dir", default=str(PAPER_ROOT.parents[1] / "Full Experiments" / "server_archive" / "trustreview" / "results" / "p2_probs"))
    args = ap.parse_args()
    m4_dir = Path(args.m4_dir)
    t0 = time.time()
    inputs = bc.load_inputs("test")
    y = np.asarray([r["label"] for r in inputs], dtype=np.int64)
    n = len(inputs)
    lock = bc.read_json(E3_ROOT / "results" / "thresholds_lock.json")
    summary_in = bc.read_json(E3_ROOT / "results" / "E3_summary.json")
    bnpz = np.load(E3_ROOT / "results" / "E3_bootstrap_values.npz", allow_pickle=False)
    weights = np.load(bc.E2_ROOT / "results" / "bootstrap_test_weights.npz", allow_pickle=False)["weights"].astype(np.int64)
    if weights.shape != (1000, n):
        raise ValueError("bootstrap shape mismatch")
    # Load M4's existing ten-seed test probabilities and verify alignment with the fixed split.
    m4_probs = []
    m4_hashes = {}
    for seed in M4_SEEDS:
        p = m4_dir / f"M4_s{seed}.npz"
        m4_hashes[p.name] = bc.sha256_file(p)
        z = np.load(p, allow_pickle=True)
        mask = z["mask_test"].astype(bool)
        if int(mask.sum()) != n or not np.array_equal(z["label"].astype(np.int64)[mask], y):
            raise ValueError(f"M4 seed {seed} test labels misaligned")
        prob = np.asarray(z["prob"][mask], dtype=np.float64)
        if not np.all(np.isfinite(prob)):
            raise ValueError("nonfinite M4 probability")
        m4_probs.append(prob)
    m4_point = {m: [] for m in METRICS}
    m4_boot = {m: [] for m in METRICS}
    for si, prob in enumerate(m4_probs):
        pm = bc.metrics_at_threshold(y, prob, M4_THRESHOLD)
        for m in METRICS:
            m4_point[m].append(float(pm[m]))
            arr = np.empty(len(weights), dtype=np.float64)
            for b in range(len(weights)):
                arr[b] = bc.weighted_metrics(y, prob, M4_THRESHOLD, weights[b])[m]
            m4_boot[m].append(arr)
        print(f"m4_boot seed={si} done t={time.time()-t0:.1f}s", flush=True)
    pointbase = {}
    baseline_boot = {}
    for name in ORDER:
        t = float(lock["methods"][name]["threshold"])
        spec_path = E3_ROOT / "scores" / f"{SLUG[name]}_test.csv" if name != "AlignScore-large" else bc.E2_ROOT / "scores" / "alignscore_test.csv"
        with open(spec_path, "r", encoding="utf-8", newline="") as f:
            raw = sorted(list(csv.DictReader(f)), key=lambda r: int(r["row_id"]))
        if [int(r["row_id"]) for r in raw] != [r["row_id"] for r in inputs]:
            raise ValueError("baseline row order mismatch")
        s = np.asarray([float(r["fake_score"]) for r in raw], dtype=np.float64)
        pointbase[name] = bc.metrics_at_threshold(y, s, t)
        for m in METRICS:
            key = f"{SLUG[name]}__{m}"
            if key not in bnpz.files:
                raise KeyError(key)
            baseline_boot[(name, m)] = bnpz[key].astype(np.float64)
    rows = []
    for name in ORDER:
        for m in METRICS:
            mboot = np.mean(np.stack(m4_boot[m], axis=0), axis=0)
            db = mboot - baseline_boot[(name, m)]
            if not np.all(np.isfinite(db)):
                raise ValueError("nonfinite bootstrap difference")
            n_valid = int(len(db))
            n_pos = int(np.sum(db > 0))
            p_raw = float(2.0 * min(n_pos, n_valid - n_pos) / n_valid)
            lo, hi = np.quantile(db, [0.025, 0.975])
            pointm4 = float(np.mean(m4_point[m]))
            delta = pointm4 - float(pointbase[name][m])
            k = int(sum(x > float(pointbase[name][m]) for x in m4_point[m]))
            rows.append({"method": name, "family": FAMILY[name], "role": ROLE[name], "metric": m, "m4_mean": pointm4, "baseline_point": float(pointbase[name][m]), "delta_m4_minus_baseline": delta, "ci_low": float(lo), "ci_high": float(hi), "p_raw_two_sided": p_raw, "n_boot_valid": n_valid, "n_bootstrap_diffs_positive": n_pos, "k_m4_seeds_above_baseline": k, "n_m4_seeds": len(M4_SEEDS), "verdict_path": verdict_path(delta, lo, hi, p_raw)})
    p_adj = holm([r["p_raw_two_sided"] for r in rows])
    for r, p in zip(rows, p_adj):
        r["p_holm_m15"] = float(p)
        r["verdict_path"] = verdict_path(r["delta_m4_minus_baseline"], r["ci_low"], r["ci_high"], p)
    # Method-level claim requires both implementations of cosine or NLI to give the same verdict.
    method_verdicts = {}
    for fam in ("cosine", "nli", "alignscore"):
        method_verdicts[fam] = {}
        frows = [r for r in rows if r["family"] == fam]
        for m in METRICS:
            vr = [r["verdict_path"] for r in frows if r["metric"] == m]
            method_verdicts[fam][m] = vr[0] if len(set(vr)) == 1 else 'Uncertain (dual-setting inconsistency)'
    for r in rows:
        r["verdict_method_level"] = method_verdicts[r["family"]][r["metric"]]
    fields = ["method", "family", "role", "metric", "m4_mean", "baseline_point", "delta_m4_minus_baseline", "ci_low", "ci_high", "p_raw_two_sided", "p_holm_m15", "n_boot_valid", "n_bootstrap_diffs_positive", "k_m4_seeds_above_baseline", "n_m4_seeds", "verdict_path", "verdict_method_level"]
    bc.write_csv(E3_ROOT / "results" / "E3_vs_M4.csv", fields, rows)
    sm = {"m4_seeds": M4_SEEDS, "m4_threshold": M4_THRESHOLD, "delta_direction": "mean over ten M4 seeds minus frozen baseline", "metrics": METRICS, "paths": ORDER, "m": 15, "holm": "single step-down across all 15 rows", "alpha": 0.05, "equivalence_margin": bc.BOOTSTRAP_OFFSET, "m4_point_means": {m: float(np.mean(m4_point[m])) for m in METRICS}, "m4_prob_files_sha256": m4_hashes, "method_verdicts": method_verdicts, "comparisons": rows, "bootstrap_seed": bc.BOOTSTRAP_SEED, "bootstrap_reps": bc.BOOTSTRAP_REPS, "equal_baseline_weights_note": "same 1000 paper-cluster resamples for M4 and baselines", "runtime_seconds": round(time.time() - t0, 1)}
    bc.write_json(E3_ROOT / "results" / "E3_vs_M4_summary.json", sm)
    e2_rows = [r for r in rows if r["family"] == "alignscore"]
    e2view = {"source": "E3/results/E3_vs_M4_summary.json", "source_sha256": bc.sha256_file(E3_ROOT / "results" / "E3_vs_M4_summary.json"), "scope": "the three AlignScore rows of the single unified five-path x three-metric m=15 Holm family", "m": 15, "alpha": 0.05, "equivalence_margin": bc.BOOTSTRAP_OFFSET, "note": "p Holm values are the unified m=15 values and must not be recomputed as a separate m=3 family", "comparisons": e2_rows}
    bc.write_json(bc.E2_ROOT / "results" / "E2_vs_M4_summary.json", e2view)
    # Also produce a compact markdown table for the report.
    lines = ['# Unified comparison of E3 and M4', "", 'The difference direction is the mean of the ten M4 seed metrics minus the metric for that path. The 15 original two-sided bootstrap p-values are uniformly subjected to Holm step-down, m=15, α=0.05. The 95% intervals are uncorrected percentile intervals.', "", '| Method | Metric | Δ(M4−baseline) | 95% interval | p_raw | p_holm | k/10 | Path interpretation | Method-level interpretation |', "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for r in rows:
        fp = lambda q: "<0.001" if q == 0.0 else f"{q:.4f}"
        lines.append(f"| {r['method']} | {r['metric']} | {r['delta_m4_minus_baseline']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {fp(r['p_raw_two_sided'])} | {fp(r['p_holm_m15'])} | {r['k_m4_seeds_above_baseline']}/10 | {r['verdict_path']} | {r['verdict_method_level']} |")
    lines += ["", "The raw two-sided p is given by the sign proportion of 1,000 bootstrap differences. When all signs are the same, the raw p is recorded as 0; JSON/CSV retain the numeric value 0, and this table writes `p<0.001` at the lower limit of the report's resolution. After Holm correction it is likewise shown as <0.001.", "", 'Path interpretation: interval lower bound above +0.01 and Holm p<0.05 means M4 is superior; interval upper bound below −0.01 and Holm p<0.05 means the baseline is superior; interval entirely within ±0.01 means equivalence; otherwise uncertain. At the method level, this interpretation is adopted only when the full-text coverage and the official single-window paths of cosine or NLI agree.', ""]
    (E3_ROOT / "results" / "E3_vs_M4_report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("E3_M4_COMPARE_OK", method_verdicts, flush=True)


if __name__ == "__main__":
    main()
