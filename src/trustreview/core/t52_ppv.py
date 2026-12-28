# T5.2 PPV curve and manual review protocol (plan §5.6): zero-cost posterior computation, no retraining, no rerun.
# Approach: take the main case M4's test-side per-node probabilities (p2_probs, 10 seeds), compute TPR/FPR on a threshold grid (per seed, then averaged),
# Then compute PPV = TPR·π / (TPR·π + FPR·(1−π)) at different prevalence values (1%/5%/10%, plus corpus priors 36%/53% as controls).
# Report both: overall, and by subtype subset (original real vs cross-paper splice / LLM), because the two fake types differ in difficulty by an order of magnitude.
# Finally, give the score band of "which thresholds meet PPV" as the basis for manual confirmation in the high range and release in the low range.
# Usage (server, working dir ~/trustreview/proj):
#   python t52_ppv.py --out ~/trustreview/results/t52_ppv.json

import argparse
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd

PREVALENCES = [0.01, 0.05, 0.10]
SUBSETS = {"all": None, "orig_concat": ("original_review", "concatenate"), "llm": ("LLM", "LLM")}


def ppv(tpr, fpr, pi):
    den = tpr * pi + fpr * (1 - pi)
    return float(tpr * pi / den) if den > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--csv", default="data/rebu_reviews/dataset0416_rebuttal.csv")
    ap.add_argument("--val_probs", default=os.path.expanduser("~/trustreview/results/p2_probs"))
    ap.add_argument("--arm", default="M4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_thr", type=int, default=41)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    mte = g.nodes["review"].data["test_mask"].numpy().astype(bool)

    probs = []
    for s in range(10):
        f = os.path.join(args.val_probs, "%s_s%d.npz" % (args.arm, s))
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False)
            p = z["prob"].astype(np.float64)
            probs.append(p[:, 1] if p.ndim == 2 else p)
    print('%s: test-side probabilities for %d seeds' % (args.arm, len(probs)))
    thr_grid = np.round(np.linspace(0.05, 0.99, args.n_thr), 4)

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "arm": args.arm, "n_seed": len(probs), "prevalences": PREVALENCES,
           "corpus_prior": {"n_rows": int(len(df)), "prevalence": round(float(lab.mean()), 6),
                            "fake_share_orig_concat": round(float((src[lab == 1] == "concatenate").mean()), 6)},
           "note": ('PPV = TPR·π / (TPR·π + FPR·(1−π)). TPR/FPR are computed on the **test side** over a threshold grid, then averaged per seed.'
                    'The corpus prior (fake rate 53%) is far higher than in real scenarios, so the curve must be read at 1%/5%/10%,'
                    'Cannot directly cite precision on the test set.'),
           "curves": {}}

    for name, pair in SUBSETS.items():
        if name == "all":
            m = mte.copy()
        elif name == "llm":
            m = mte & (src == "LLM")
        else:
            a, b = pair
            m = mte & ((src == a) | (src == b))
        y = lab[m]
        P = np.stack([p[m] for p in probs])           # (seed, n)
        rows = []
        for t in thr_grid:
            tpr = float(np.mean([((P[i] >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) for i in range(len(probs))]))
            fpr = float(np.mean([((P[i] >= t) & (y == 0)).sum() / max(1, (y == 0).sum()) for i in range(len(probs))]))
            rec = {"threshold": float(t), "tpr": round(tpr, 6), "fpr": round(fpr, 6)}
            for pi in PREVALENCES:
                rec["ppv_%.2f" % pi] = round(ppv(tpr, fpr, pi), 6) if ppv(tpr, fpr, pi) is not None else None
            # Alert volume at this threshold: how many items per 1000 papers are expected to need manual review
            for pi in PREVALENCES:
                rec["flags_per_1000_%.2f" % pi] = round(1000 * (tpr * pi + fpr * (1 - pi)), 3)
            rows.append(rec)
        out["curves"][name] = {"n": int(m.sum()), "n_fake": int((y == 1).sum()), "n_real": int((y == 0).sum()),
                               "positive_definition": {"all": "label=1", "orig_concat": "concatenate",
                                                       "llm": 'LLM and label=1'}[name],
                               "points": rows}
        # Threshold for meeting the target: the lowest threshold with PPV ≥ 0.5 / 0.8 (higher threshold gives higher PPV; take the smallest one that satisfies the condition)
        for pi in PREVALENCES:
            for target in (0.5, 0.8):
                ok = [r for r in rows if r["ppv_%.2f" % pi] is not None and r["ppv_%.2f" % pi] >= target]
                if ok:
                    best = min(ok, key=lambda r: r["threshold"])
                    out["curves"][name]["ppv_ge_%.1f_at_pi_%.2f" % (target, pi)] = {
                        "min_threshold": best["threshold"], "tpr": best["tpr"], "fpr": best["fpr"],
                        "ppv": best["ppv_%.2f" % pi], "recall_cost": round(1 - best["tpr"], 6),
                        "flags_per_1000": best["flags_per_1000_%.2f" % pi]}
                else:
                    out["curves"][name]["ppv_ge_%.1f_at_pi_%.2f" % (target, pi)] = None
        print('--- %s (n=%d, fake %d / real %d) ---' % (name, m.sum(), (y == 1).sum(), (y == 0).sum()))
        for pi in PREVALENCES:
            for target in (0.5, 0.8):
                v = out["curves"][name]["ppv_ge_%.1f_at_pi_%.2f" % (target, pi)]
                print('   π=%.0f%%  PPV≥%.1f:%s' % (pi * 100, target,
                      ('Threshold ≥%.2f (TPR %.3f / FPR %.3f / reviews per thousand %.1f)' % (v["min_threshold"], v["tpr"], v["fpr"], v["flags_per_1000"]))
                      if v else '**Not reached across the entire 0.05–0.99 threshold range**'))

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
