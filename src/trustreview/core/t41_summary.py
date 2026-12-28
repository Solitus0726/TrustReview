# T4.1 summary: reconstruct the three tables "variant length check + per-variant median + separability" from the per-pair details already saved by splice_injection.py.
# Computation matches the printout at the end of splice_injection.py line by line (same roc_auc_score, same positive class = splice/interleave).
# This way the item-by-item comparison with the archived records can go into the acceptance document without rerunning.
# Usage (server, working dir ~/trustreview/proj):
#   python t41_summary.py --json ~/trustreview/results/t41_splice_small400.json
#   python t41_summary.py --json ~/trustreview/results/t41_splice_full.json

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

VARIANTS = ("original", "shuffle", "splice", "interleave")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv_out", default="")
    args = ap.parse_args()

    with open(args.json, encoding="utf-8") as fh:
        d = json.load(fh)
    R = pd.DataFrame(d["records"])
    mw = d["median_words"]
    print('== %s: %d groups; no_sem=%s; paper list %s ==' % (args.json, d["n_pairs"], d.get("no_sem"),
                                                   d.get("paper_list")))
    print('== Variant length check (median word count): original %.0f / shuffle %.0f / splice %.0f / interleave %.0f =='
          % (mw["original"], mw["shuffle"], mw["splice"], mw["interleave"]))
    print()
    tags = (("lex", 'Lexical version (TF-IDF)'),) if d.get("no_sem") else (("sem", 'Semantic version (bge)'), ("lex", 'Lexical version (TF-IDF)'))
    out = {"source": args.json, "n_pairs": d["n_pairs"], "median_words": mw, "tables": {}}
    for tag, label in tags:
        cols = ["%s_%s_%s" % (tag, v, k) for v in VARIANTS for k in ("halfsim", "oddgap", "spread", "bestmean")]
        print('== %s medians across variants ==' % label)
        sub = R[cols].median().to_frame().T
        sub.index = [label]
        print(sub.to_string())
        print('  -- separability (positive class=concatenation) --')
        rows = {}
        for m in ("halfsim", "oddgap", "spread", "bestmean"):
            for other in ("original", "shuffle"):
                y = np.r_[np.ones(len(R)), np.zeros(len(R))]
                s = np.r_[R["%s_splice_%s" % (tag, m)].values, R["%s_%s_%s" % (tag, other, m)].values]
                auc_sp = float(roc_auc_score(y, s))
                s2 = np.r_[R["%s_interleave_%s" % (tag, m)].values, R["%s_%s_%s" % (tag, other, m)].values]
                auc_il = float(roc_auc_score(y, s2))
                rows["%s|splice_vs_%s" % (m, other)] = auc_sp
                rows["%s|interleave_vs_%s" % (m, other)] = auc_il
                print("     %-9s splice vs %-8s AUC %.4f | interleave vs %-8s AUC %.4f"
                      % (m, other, auc_sp, other, auc_il))
        out["tables"][tag] = rows
        print()
    if args.csv_out:
        with open(args.csv_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print('Write out %s' % args.csv_out)


if __name__ == "__main__":
    main()
