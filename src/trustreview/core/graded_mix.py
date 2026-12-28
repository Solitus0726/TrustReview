# Graded mixed set and two additional cells (plan §2.5 / experiment_plan T1.4).
# Six main cells: mode (block = replace a whole block at the tail / interleave = replace at equal intervals) × ratio p ∈ {0.10, 0.25, 0.50};
# Add two more cells:
# legit_hetero: donor is replaced with claims from other reviews of the same paper (internally heterogeneous too, but from a legitimate source);
# allfake_paper: all reviews of the whole paper are replaced (acknowledges the structural blind spot of within-paper normalization; used for paper-level metrics).
# The six cells share the same base reviews and the same unmodified control rows (paired design: control rows are computed only once).
# Pool and construction rules follow the plan exactly: original real reviews on the test side, claim ≥ 10; replacement count = round(p × number of claims);
# donor takes an equal number of claims from another paper's review; if the donor-to-original review word-count ratio is > 2, resample; random seed is fixed (--seed).
# Each variant carries a claim-level source tag (A=original text / B=external, with B also recording the donor claim index), for LLM-assisted auditing and manual spot checks.
# Usage (server, working dir ~/trustreview/proj):
#   python graded_mix.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --out ../results/graded_mix.jsonl --meta_out ../results/graded_mix.meta.json \
#       --sample_out ../results/graded_mix_sample.csv --seed 0

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

import edge_weight as EW

MIN_CLAIMS_DEFAULT = 10
WORD_RATIO_MAX = 2.0
MODES = ("block", "interleave")
PS = (0.10, 0.25, 0.50)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pick_positions(n, k):
    # Same rule as segment B in mix_sensitivity.py: evenly spaced positions (including first and last)
    return set(np.linspace(0, n - 1, k).astype(int).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True, help='Half-mixed set JSONL')
    ap.add_argument("--meta_out", required=True, help='Construct metadata JSON')
    ap.add_argument("--sample_out", default="", help='Sampling verification checklist CSV')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_claims", type=int, default=MIN_CLAIMS_DEFAULT)
    ap.add_argument("--legit_p", type=float, default=0.25, help='Ratio used for valid heterogeneous cells (aligned with block_p25)')
    ap.add_argument("--min_claim_words", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help='Only process the first N base reviews (for smoke testing)')
    args = ap.parse_args()
    EW.set_segmenter("v1")

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["source"] = df["source"].astype(str)
    df["_row_id"] = np.arange(len(df))
    reviews = df["review"].fillna("").astype(str).tolist()
    claims_by_row = {i: EW.sentences(t, min_words=args.min_claim_words) for i, t in enumerate(reviews)}
    words_by_row = {i: len(t.split()) for i, t in enumerate(reviews)}

    papers = sorted(df.Paper_id.unique().tolist())
    _, _, te_p = EW.split_papers(papers, args.seed)
    te_p = set(te_p)
    test_mask = df.Paper_id.isin(te_p).to_numpy()

    src = df["source"].to_numpy()
    lab = df["label"].to_numpy().astype(int)
    n_claim = np.array([len(claims_by_row[i]) for i in range(len(df))])

    # Measured pool values (the plan §2.5 requires reporting these two numbers)
    pool_report = {
        "test_papers": len(te_p),
        "test_rows": int(test_mask.sum()),
        "test_orig_real_rows": int(((lab == 0) & (src == "original_review") & test_mask).sum()),
        "test_orig_real_rows_claim_ge_min": int(((lab == 0) & (src == "original_review") & test_mask
                                                & (n_claim >= args.min_claims)).sum()),
        "all_orig_real_rows": int(((lab == 0) & (src == "original_review")).sum()),
        "all_orig_real_rows_claim_ge_min": int(((lab == 0) & (src == "original_review")
                                               & (n_claim >= args.min_claims)).sum()),
    }

    base_ids = [i for i in range(len(df))
                if lab[i] == 0 and src[i] == "original_review" and test_mask[i] and n_claim[i] >= args.min_claims]
    if args.limit:
        base_ids = base_ids[:args.limit]
    donor_ids = list(base_ids)                      # donor pool = the same batch of test-side real reviews (another paper)
    donor_paper = {i: df.Paper_id.iat[i] for i in donor_ids}
    print('test-side papers %d / rows %d; original real reviews %d rows, of which claim ≥ %d: %d rows (= base reviews and donor pool)'
          % (pool_report["test_papers"], pool_report["test_rows"], pool_report["test_orig_real_rows"],
             args.min_claims, len(base_ids)))

    rng = np.random.RandomState(args.seed)
    # donor selection: another paper, word-count ratio ≤ 2; draw a candidate first, resample if it fails (up to 20 times), and if it still fails take the candidate with the smallest ratio
    donor_cache = {}

    def choose_donor(base_id, exclude_paper, k):
        key = (base_id, exclude_paper, k)
        if key in donor_cache:
            return donor_cache[key]
        w_base = words_by_row[base_id]
        cands = [d for d in donor_ids if donor_paper[d] != exclude_paper and len(claims_by_row[d]) >= k]
        if not cands:
            donor_cache[key] = (None, None, 0)
            return donor_cache[key]
        best, best_ratio, attempts = None, None, 0
        for _ in range(20):
            attempts += 1
            d = cands[rng.randint(len(cands))]
            ratio = max(w_base, words_by_row[d]) / max(1, min(w_base, words_by_row[d]))
            if best is None or ratio < best_ratio:
                best, best_ratio = d, ratio
            if ratio <= WORD_RATIO_MAX:
                break
        donor_cache[key] = (best, best_ratio, attempts)
        return donor_cache[key]

    rows_out = []
    stats = defaultdict(lambda: {"n_variants": 0, "n_skipped": 0, "ratio_ok": 0, "ratio_bad": 0,
                                 "attempts": 0, "k_sum": 0})

    def make_variant(base_id, cell, mode, p, donor_id, donor_claim_idx, k, extra=None):
        base_claims = claims_by_row[base_id]
        n = len(base_claims)
        if mode == "block":
            keep = base_claims[:n - k]
            mixed = [{"text": t, "source": "A", "pos": j} for j, t in enumerate(keep)]
            mixed += [{"text": claims_by_row[donor_id][j], "source": "B", "pos": n - k + j,
                       "donor_claim_index": int(j)} for j in range(k)]
        else:
            pos_set = pick_positions(n, k)
            mixed, bi = [], 0
            for j, t in enumerate(base_claims):
                if j in pos_set and bi < k:
                    mixed.append({"text": claims_by_row[donor_id][donor_claim_idx[bi]], "source": "B",
                                  "pos": j, "donor_claim_index": int(donor_claim_idx[bi])})
                    bi += 1
                else:
                    mixed.append({"text": t, "source": "A", "pos": j})
        text = " ".join(c["text"] for c in mixed)
        rec = {"uid": "%s_%d" % (cell, base_id), "cell": cell, "mode": mode, "p": p,
               "base_id": int(base_id), "paper_id": df.Paper_id.iat[base_id],
               "donor_id": int(donor_id), "donor_paper_id": df.Paper_id.iat[donor_id],
               "n_claim_base": int(n), "k_replaced": int(k),
               "words_base": int(words_by_row[base_id]), "words_variant": int(len(text.split())),
               "claims": mixed, "text": text}
        if extra:
            rec.update(extra)
        return rec

    for base_id in base_ids:
        n = len(claims_by_row[base_id])
        host_paper = df.Paper_id.iat[base_id]
        for mode in MODES:
            for p in PS:
                cell = "%s_p%02d" % (mode, int(round(p * 100)))
                k = max(1, int(round(n * p)))
                donor, ratio, attempts = choose_donor(base_id, host_paper, k)
                stats[cell]["attempts"] += attempts
                if donor is None:
                    stats[cell]["n_skipped"] += 1
                    continue
                d_idx = list(rng.permutation(len(claims_by_row[donor]))[:k])
                if mode == "block":
                    # Whole-block replacement: the donor takes a contiguous segment (same meaning as "tail whole-block overwrite" in mix_sensitivity; here the first k entries of the donor are used)
                    d_idx = list(range(k))
                rows_out.append(make_variant(base_id, cell, mode, p, donor, d_idx, k,
                                             {"donor_word_ratio": float(ratio),
                                              "donor_resample_attempts": int(attempts),
                                              "donor_ratio_ok": bool(ratio <= WORD_RATIO_MAX)}))
                stats[cell]["n_variants"] += 1
                stats[cell]["k_sum"] += k
                stats[cell]["ratio_ok" if ratio <= WORD_RATIO_MAX else "ratio_bad"] += 1

        # Valid heterogeneous cell: replace the donor with a claim from another review of the same paper
        cell = "legit_hetero_p%02d" % int(round(args.legit_p * 100))
        k = max(1, int(round(n * args.legit_p)))
        same_paper = [j for j in range(len(df))
                      if df.Paper_id.iat[j] == host_paper and j != base_id and lab[j] == 0
                      and len(claims_by_row[j]) >= k]
        if same_paper:
            donor = min(same_paper, key=lambda j: abs(words_by_row[j] - words_by_row[base_id]))
            ratio = max(words_by_row[base_id], words_by_row[donor]) / max(1, min(words_by_row[base_id], words_by_row[donor]))
            d_idx = list(range(k))
            rows_out.append(make_variant(base_id, cell, "block", args.legit_p, donor, d_idx, k,
                                         {"donor_word_ratio": float(ratio),
                                          "donor_resample_attempts": 0,
                                          "donor_ratio_ok": bool(ratio <= WORD_RATIO_MAX),
                                          "donor_within_same_paper": True}))
            stats[cell]["n_variants"] += 1
            stats[cell]["k_sum"] += k
            stats[cell]["ratio_ok" if ratio <= WORD_RATIO_MAX else "ratio_bad"] += 1
        else:
            stats[cell]["n_skipped"] += 1

    # Control row: the same batch of base reviews unchanged, computed once
    for base_id in base_ids:
        rows_out.append({"uid": "control_%d" % base_id, "cell": "control", "mode": "none", "p": 0.0,
                         "base_id": int(base_id), "paper_id": df.Paper_id.iat[base_id],
                         "donor_id": None, "donor_paper_id": None,
                         "n_claim_base": int(len(claims_by_row[base_id])), "k_replaced": 0,
                         "words_base": int(words_by_row[base_id]),
                         "words_variant": int(words_by_row[base_id]),
                         "claims": [{"text": t, "source": "A", "pos": j}
                                    for j, t in enumerate(claims_by_row[base_id])],
                         "text": reviews[base_id]})

    # All-fake-paper cells: replace all reviews of "papers that have a base review" (100% of claims come from another paper)
    host_papers = sorted({df.Paper_id.iat[b] for b in base_ids})
    per_paper_rows = defaultdict(list)
    for i in range(len(df)):
        per_paper_rows[df.Paper_id.iat[i]].append(i)
    allfake = 0
    for host in host_papers:
        rids = per_paper_rows[host]
        for i in rids:
            n = len(claims_by_row[i])
            if n == 0:
                continue
            donor, ratio, attempts = choose_donor(i, host, n)
            if donor is None:
                continue
            d_idx = list(range(n)) if len(claims_by_row[donor]) >= n else None
            if d_idx is None:
                continue
            rows_out.append(make_variant(i, "allfake_paper", "block", 1.0, donor, d_idx, n,
                                         {"donor_word_ratio": float(ratio),
                                          "donor_resample_attempts": int(attempts),
                                          "donor_ratio_ok": bool(ratio <= WORD_RATIO_MAX),
                                          "paper_row_ids": [int(x) for x in rids],
                                          "paper_label_row": int(i)}))
            allfake += 1
    stats["allfake_paper"]["n_variants"] = allfake

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Sampling verification checklist
    if args.sample_out:
        per_cell = defaultdict(list)
        for r in rows_out:
            per_cell[r["cell"]].append(r)
        with open(args.sample_out, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cell", "uid", "base_id", "paper_id", "donor_id", "donor_paper_id",
                        "n_claim_base", "k_replaced", "donor_word_ratio", "donor_ratio_ok",
                        "n_claims_in_record", "n_B_claims", "words_variant", "text_head_400"])
            for cell in sorted(per_cell):
                lst = sorted(per_cell[cell], key=lambda r: r["uid"])
                for r in lst[:5]:
                    nb = sum(1 for c in r["claims"] if c["source"] == "B")
                    ratio = r.get("donor_word_ratio")
                    w.writerow([cell, r["uid"], r["base_id"], r["paper_id"], r["donor_id"],
                                r["donor_paper_id"], r["n_claim_base"], r["k_replaced"],
                                ("%.3f" % ratio) if ratio else "",
                                r.get("donor_ratio_ok", ""), len(r["claims"]), nb,
                                r["words_variant"], r["text"][:400].replace("\n", " ")])

    # Consistency self-check: the number of B entries in a variant must equal k_replaced; control rows contain no B
    bad = 0
    for r in rows_out:
        nb = sum(1 for c in r["claims"] if c["source"] == "B")
        if nb != r["k_replaced"]:
            bad += 1
    counts = Counter(r["cell"] for r in rows_out)
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(os.path.abspath(__file__)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "csv": os.path.abspath(args.csv), "csv_sha256": sha256_file(args.csv),
        "seed": args.seed, "min_claims": args.min_claims, "min_claim_words": args.min_claim_words,
        "segmenter": "v1", "word_ratio_max": WORD_RATIO_MAX,
        "split": 'paper-grouped 70/15/15 (EW.split_papers seed=%d), using only original true reviews on the test side' % args.seed,
        "pool": pool_report,
        "cells": {c: dict(v) for c, v in stats.items()},
        "row_counts": dict(counts),
        "n_rows_total": len(rows_out),
        "consistency_check": {"rows_with_B_count_mismatch": bad},
        "legit_hetero": {"p": args.legit_p, "mode": "block", "donor": 'Claims from other real reviews of the same paper'},
        "allfake_paper": {"donor": "All claims of another paper's review (100% replacement)",
                          "papers": len(host_papers), "rows": allfake},
        "note": 'The six cells share the same batch of base reviews; control rows are counted only once; each row carries a claim-level source tag (A=original text, B=external)',
    }
    json.dump(meta, open(args.meta_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print('Write out %s (%d rows)' % (os.path.abspath(args.out), len(rows_out)))
    print('Pool: %d rows on the test side, %d rows with original true, %d rows with claim≥%d'
          % (pool_report["test_rows"], pool_report["test_orig_real_rows"], args.min_claims,
             pool_report["test_orig_real_rows_claim_ge_min"]))
    print("%-18s %10s %10s %10s %10s" % ('Cell', 'Number of variants', 'Skip', 'donor ratio >2', 'Average number of replacements'))
    for cell in sorted(counts):
        s = stats.get(cell, {})
        nv = counts[cell]
        print("%-18s %10d %10d %10d %10.2f"
              % (cell, nv, s.get("n_skipped", 0), s.get("ratio_bad", 0),
                 (s.get("k_sum", 0) / nv) if nv and cell != "control" else 0.0))
    print('Consistency self-check: rows where B count does not match k_replaced = %d (should be 0)' % bad)


if __name__ == "__main__":
    main()
