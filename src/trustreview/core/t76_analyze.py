# T7.6 analysis: same-seed paired comparison of the other two ablations in paper Table 3 (text representation, attention aggregation) against the M0|3t baseline.
# Protocol matches the relation ablation: three graph types + residual base, paired by seed; intervals use paper cluster bootstrap 1,000 times,
# Within each replicate, recompute per seed then average (including seed variance). Use ±0.01 equivalence bound for interpretation.
#
# Usage (server, working dir ~/trustreview/proj):
#   python t76_analyze.py --map ~/trustreview/out/t76_launch_map.tsv --out ~/trustreview/out/t76_result.json

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
SAVES = "saves/MECCH/all_3type_paper"
BASE_ARMS = ["M0|3t"]          # Baseline: three graph types + residual, no injection features
BOUND = 0.01


def auroc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help='Dispatch table tag/gpu/seed/dir')
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default=os.path.expanduser("~/trustreview/out/t74_runs.tsv"),
                    help='run summary produced by index_runs.py (used to identify baseline runs)')
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--boot_seed", type=int, default=20260924)
    a = ap.parse_args()

    df = pd.read_csv(CSV)
    paper = df["Paper_id"].values

    # --- Baseline runs: always compare all knobs in run_args, not by arm label
    # Pitfall: the index's arm is derived only from the injection column, so attention variants (--context_encoder attention) are also labeled M0|3t,
    # After finishing it would masquerade as the baseline and collide with the real baseline on the same seed. So run_args.json must be read and checked item by item.
    def is_clean_base(dirnum):
        p = os.path.join(SAVES, str(dirnum), "run_args.json")
        if not os.path.exists(p):
            return False
        with open(p, encoding="utf-8") as fh:
            ra = json.load(fh)
        return (ra.get("context_encoder") == "mean" and ra.get("no_text") is False
                and ra.get("no_ewrite") is False and ra.get("no_eabout") is False
                and ra.get("no_ereview") is False and ra.get("residual") is True
                and ra.get("n_epochs") == 500 and ra.get("patience") == 50
                and ra.get("edge_feature") in ("none", None))

    idx = pd.read_csv(a.index, sep="\t")
    cand = idx[(idx["dataset"] == "all_3type_paper") & (idx["arm"].isin(BASE_ARMS))
               & (idx["status"] == "done")]
    cand = cand[[is_clean_base(r) for r in cand["run"]]]
    dup = cand["seed"][cand["seed"].duplicated()].tolist()
    assert not dup, 'There are multiple runs with the same seed in the baseline; manual confirmation needed: %s' % dup
    base_dir = {int(r["seed"]): str(r["run"]) for _, r in cand.iterrows()}
    print('Baseline M0|3t (already filtered by run_args) available seed→dir:', base_dir)

    # --- Newly run runs
    mp = pd.read_csv(a.map, sep="\t")
    blocks = {}
    for _, r in mp.iterrows():
        blocks.setdefault(r["tag"], {})[int(r["seed"])] = str(r["dir"])
    print('New run:', {k: v for k, v in blocks.items()})

    def load(dirnum):
        z = np.load(os.path.join(SAVES, str(dirnum), "test_predictions.npz"))
        return z["node_id"], z["prob"][:, 1], z["label"]

    out = {"dataset": "all_3type_paper", "equivalence_bound": BOUND,
           "base_arm": BASE_ARMS[0], "base_dir": base_dir, "blocks": {}}

    for tag, seeds in blocks.items():
        common = sorted(set(seeds) & set(base_dir))
        if not common:
            print('!! %s has no common seed with the baseline' % tag)
            continue
        # Skip blocks that have not finished yet (missing test_predictions.npz) without blocking the other blocks
        missing = [s for s in common
                   if not os.path.exists(os.path.join(SAVES, str(seeds[s]), "test_predictions.npz"))
                   or not os.path.exists(os.path.join(SAVES, str(base_dir[s]), "test_predictions.npz"))]
        if missing:
            print('-- %s has not finished running yet (missing prediction seeds: %s), skipped this round' % (tag, missing))
            out.setdefault("pending_blocks", {})[tag] = {"missing_seeds": missing,
                                                         "seeds_in_map": sorted(seeds)}
            continue
        per_seed, probs = [], {}
        nid0 = None
        for s in common:
            nb, pb, lb = load(base_dir[s])
            nv, pv, lv = load(seeds[s])
            assert np.array_equal(nb, nv) and np.array_equal(lb, lv), 'test node mismatch'
            assert int((df["label"].values[nb] != lb).sum()) == 0, 'Label does not match CSV'
            if nid0 is None:
                nid0 = nb
            ab, av = auroc(lb, pb), auroc(lv, pv)
            per_seed.append({"seed": s, "base_dir": base_dir[s], "var_dir": seeds[s],
                             "auroc_base": ab, "auroc_var": av, "delta": av - ab})
            probs[s] = (pb, pv)
        d = np.array([x["delta"] for x in per_seed])
        y = df["label"].values[nid0]
        pap = paper[nid0]

        # Paper clustering bootstrap: within each replicate, recompute AUROC per seed, then average
        rng = np.random.default_rng(a.boot_seed)
        papers = np.unique(pap)
        rows_by_paper = {p: np.where(pap == p)[0] for p in papers}
        diffs = []
        for _ in range(a.n_boot):
            pick = rng.choice(papers, size=len(papers), replace=True)
            rows = np.concatenate([rows_by_paper[p] for p in pick])
            yy = y[rows]
            if len(np.unique(yy)) < 2:
                continue
            ds = [auroc(yy, probs[s][1][rows]) - auroc(yy, probs[s][0][rows]) for s in common]
            diffs.append(float(np.mean(ds)))
        lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (None, None))
        if lo is None:
            verdict = 'Insufficient samples'
        elif lo > BOUND:
            verdict = 'Superior'
        elif hi < -BOUND:
            verdict = 'Worse than baseline'
        elif lo >= -BOUND and hi <= BOUND:
            verdict = 'equivalent'
        else:
            verdict = 'Uncertain'
        out["blocks"][tag] = {
            "seeds": common, "per_seed": per_seed,
            "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "ci95_by_paper": [float(lo), float(hi)], "n_boot_used": len(diffs),
            "n_papers": int(len(papers)), "verdict_vs_equiv": verdict,
            "acc_mean": None,
        }
        print("%-14s seeds=%s ΔAUROC=%+.4f [%+.4f, %+.4f] %s"
              % (tag, common, d.mean(), lo, hi, verdict))

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('Write out', a.out)


if __name__ == "__main__":
    main()
