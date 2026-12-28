# T5.3 cheap fact-check control (the "cheap fact-check" row in plan §4.2).
# Spec (copied from the plan):
# * Technical terms = words whose IDF in the paper-side corpus is above the median + model-name-style tokens that are all-caps, camelCase, or contain digits;
# * On the paper-side text, do exact and de-pluralized matching (token-level exact, plus s/es/ies de-pluralized variants);
# * Score = unmatched word count / total technical words (higher is more suspicious; rows with no technical words are scored 0 and counted separately);
# * Two versions: `ta` = title+abstract (covers the whole corpus); `tab` = title+abstract+body sections
# (covers only papers with sections; coverage must be reported alongside);
# * Thresholds are set on the validation set (highest accuracy on a 0.05, 0.95 grid), and the test set is evaluated only once;
# * Outputs per-row scores for the paired bootstrap in confirmatory comparison 9 of T2.3 (M4 vs cheap fact-checking).
# Usage (server, working dir ~/trustreview/proj):
#   python cheap_factcheck.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --sections data/sections/sections.jsonl --dataset all_2type_paper \
#       --out ~/trustreview/results/t53_factcheck.json --scores_out ~/trustreview/results/t53_factcheck_scores.npz

import argparse
import json
import os
import re
from collections import Counter
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

HEAD_NUM = re.compile(r"^[\d.]+\s*")
DROP_HEAD = re.compile(r"^(references|bibliography|acknowledg|appendix|supplement)")
ABSTRACT_HEAD = re.compile(r"^abstract\b")
CAMEL = re.compile(r"\b(?:[A-Z][a-z0-9]+){2,}\b")
ACRONYM = re.compile(r"\b[A-Z]{2,}[0-9]*\b")
WITHNUM = re.compile(r"\b[A-Za-z][A-Za-z\-]*[0-9][A-Za-z0-9\-]*\b")
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")
PAIRS = {"orig_concat": ("original_review", "concatenate"),
         "orig_llmf": ("original_review", "LLM"),
         "llmr_llmf": ("LLM", "LLM")}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def variants(t):
    # Exact + depluralized (plan §4.2 explicitly requires "exact and depluralized matching")
    w = norm(t)
    out = {w} if w else set()
    if w.endswith("ies") and len(w) > 4:
        out.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        out.add(w[:-2])
    if w.endswith("s") and len(w) > 3:
        out.add(w[:-1])
    return {x for x in out if x}


def load_body(path):
    # Body sections: drop abstract/references/... (same rule as build_merged_graph and t47)
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        parts = []
        for sec in rec.get("sections", []):
            nm = HEAD_NUM.sub("", str(sec.get("title", "")).strip()).strip().lower()
            if ABSTRACT_HEAD.match(nm) or DROP_HEAD.match(nm):
                continue
            t = str(sec.get("text", "")).strip()
            if t:
                parts.append(t)
        if parts:
            out[str(rec["paper_id"])] = " ".join(parts)
    return out


def token_set(text):
    return {norm(t) for t in TOKEN.findall(str(text)) if norm(t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sections", default="")
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores_out", default="")
    ap.add_argument("--idf_quantile", type=float, default=0.5)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    lab = df["label"].astype(int).to_numpy()
    src = df["source"].astype(str).to_numpy()

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    assert np.array_equal(row_id, np.arange(len(row_id))), 'The review node indices in the graph are inconsistent with the CSV row numbers'
    side = np.full(len(row_id), "?", dtype=object)
    for nm in ("train", "val", "test"):
        side[g.nodes["review"].data["%s_mask" % nm].numpy().astype(bool)] = nm

    # IDF of the paper-side corpus (per paper, title+abstract)
    first = df.drop_duplicates("Paper_id")
    docs = (first["title"].fillna("").astype(str) + " " + first["abstract"].fillna("").astype(str)).tolist()
    dfcount = Counter()
    for t in docs:
        dfcount.update({w.lower() for w in WORD.findall(t)})
    N = len(docs)
    idf = {w: float(np.log(N / (1 + c))) for w, c in dfcount.items()}
    thr = float(np.quantile(list(idf.values()), args.idf_quantile))

    def tech_terms_typed(text):
        # Return separately by word type for sensitivity: model-name style (camelCase/all caps/contains digits) and IDF words (by quantile threshold).
        # Must be viewed separately: the median of the IDF distribution falls at df≈1, so "above the median" is effectively ≈"appears in only 1 paper",
        # This definition may degenerate; reporting only the merged figure makes it look like the baseline was always this weak (the same pitfall was hit in T4.7).
        ml = set()
        for rx in (CAMEL, ACRONYM, WITHNUM):
            ml |= {m for m in rx.findall(str(text))}
        return ml

    def idf_terms(text, q):
        t = float(np.quantile(list(idf.values()), q))
        out = set()
        for w in WORD.findall(str(text)):
            lw = w.lower()
            if idf.get(lw, 0.0) >= t and len(lw) >= 4:
                out.add(lw)
        return out

    thr = float(np.quantile(list(idf.values()), args.idf_quantile))

    def tech_terms(text):
        return tech_terms_typed(text) | idf_terms(text, args.idf_quantile)

    body = load_body(args.sections) if args.sections else {}
    print('%d papers; body sections cover %d papers; IDF threshold %.4f (quantile %.2f)' % (N, len(body), thr, args.idf_quantile))

    # Token set per paper: ta = title+abstract; tab = ta plus body sections (papers without sections are equivalent to ta)
    tok_ta, tok_tab = {}, {}
    for _, r in first.iterrows():
        p = r["Paper_id"]
        ta = token_set(str(r["title"]) + " " + str(r["abstract"]))
        tok_ta[p] = ta
        tok_tab[p] = ta | token_set(body[p]) if p in body else ta

    n = len(df)
    # Per row, count misses for the three word-type definitions: combined (scheme definition), model_like (model-name style only), idf_only (IDF words only)
    MODES = {"combined": lambda t: tech_terms(t),
             "model_like": tech_terms_typed,
             "idf_only": lambda t: idf_terms(t, args.idf_quantile)}
    unhit = {m: {"ta": np.zeros(n), "tab": np.zeros(n)} for m in MODES}
    n_terms_by_mode = {m: np.zeros(n, dtype=np.int64) for m in MODES}
    for i in range(n):
        txt = df["review"].iat[i]
        p = df.Paper_id.iat[i]
        for m, fn in MODES.items():
            terms = fn(txt)
            n_terms_by_mode[m][i] = len(terms)
            if not terms:
                continue
            var = {t: variants(t) for t in terms}
            unhit[m]["ta"][i] = sum(1 for t in terms if not (var[t] & tok_ta[p]))
            unhit[m]["tab"][i] = sum(1 for t in terms if not (var[t] & tok_tab[p]))
    n_terms = n_terms_by_mode["combined"]
    score = {m: {v: np.divide(unhit[m][v], np.maximum(n_terms_by_mode[m], 1),
                              out=np.zeros(n), where=n_terms_by_mode[m] > 0)
                 for v in ("ta", "tab")} for m in MODES}
    score_ta, score_tab = score["combined"]["ta"], score["combined"]["tab"]
    print('Row-by-row scoring complete; rows with no technical words: %d (%.4f), their score is recorded as 0' % (int((n_terms == 0).sum()),
                                                     float((n_terms == 0).mean())))
    for m in MODES:
        print('  Word type %-11s rows with words %d, median words per row %.0f'
              % (m, int((n_terms_by_mode[m] > 0).sum()), float(np.median(n_terms_by_mode[m][n_terms_by_mode[m] > 0])) if (n_terms_by_mode[m] > 0).any() else 0))

    def val_thr(s):
        m = side == "val"
        cand = np.linspace(0.0, 1.0, 101)
        accs = [accuracy_score(lab[m], (s[m] >= t).astype(int)) for t in cand]
        return float(cand[int(np.argmax(accs))])

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "spec": 'Plan §4.2: technical words = words whose paper-side IDF is above the median + consecutive uppercase/camelCase/token containing digits;'
                   'Exact and de-pluralized matching; score = number of unmatched words / total technical words; threshold set on validation set; test set evaluated only once',
           "idf_quantile": args.idf_quantile, "idf_threshold": thr,
           "n_papers": N, "n_section_papers": len(body),
           "section_coverage": round(len(body) / N, 6) if N else None,
           "n_rows": n, "n_rows_no_terms": int((n_terms == 0).sum()),
           "share_rows_no_terms": round(float((n_terms == 0).mean()), 6),
           "versions": {}}

    def evaluate(name, s):
        vthr = val_thr(s)
        mte = side == "test"
        rec = {"val_threshold": round(vthr, 6),
               "test_accuracy": round(float(accuracy_score(lab[mte], (s[mte] >= vthr).astype(int))), 6),
               "test_auroc": round(float(roc_auc_score(lab[mte], s[mte])), 6),
               "test_tpr": round(float(((s[mte] >= vthr) & (lab[mte] == 1)).sum() / max(1, (lab[mte] == 1).sum())), 6),
               "test_fpr": round(float(((s[mte] >= vthr) & (lab[mte] == 0)).sum() / max(1, (lab[mte] == 0).sum())), 6),
               "score_mean_fake": round(float(s[mte][(lab[mte] == 1)].mean()), 6),
               "score_mean_real": round(float(s[mte][(lab[mte] == 0)].mean()), 6),
               "subsets": {}}
        # Typing subset: consistent with T4.9 / T2.2 (positive class = the latter)
        for k, (a, b) in PAIRS.items():
            if k == "llmr_llmf":
                m = mte & (src == "LLM")
            else:
                m = mte & ((src == a) | (src == b))
            y = (src[m] == b).astype(int)
            if len(np.unique(y)) < 2:
                continue
            rec["subsets"][k] = {"n": int(m.sum()), "positive": b,
                                 "auroc": round(float(roc_auc_score(y, s[m])), 6),
                                 "accuracy_at_val_thr": round(float(accuracy_score(y, (s[m] >= vthr).astype(int))), 6)}
        return rec

    out["versions"]["ta"] = evaluate("ta", score_ta)
    out["versions"]["tab"] = evaluate("tab", score_tab)
    # Sensitivity: word-type definition (scheme definition vs model-name style only vs IDF words only). The IDF median falls at df≈1,
    # "above median" ≈ "appeared in only 1 paper", so both columns are required; otherwise you cannot tell whether a weak baseline comes from the definition.
    out["sensitivity_term_type"] = {
        "%s|%s" % (m, v): {k: val for k, val in evaluate("%s|%s" % (m, v), score[m][v]).items()
                           if k in ("val_threshold", "test_accuracy", "test_auroc", "test_tpr", "test_fpr")}
        for m in MODES for v in ("ta", "tab")}
    out["sensitivity_note"] = ('`model_like` keeps only camelCase/all-caps/tokens containing digits (i.e., what the LLM was asked to fabricate'
                               "'method/module name'), `idf_only` keeps only words with IDF above the median; both columns are diagnostics only,"
                               "The plan's convention is `combined`. The document frequency corresponding to the median IDF is also recorded in idf_df_at_threshold.")
    out["idf_median_df"] = float(np.median([c for c in dfcount.values()]))
    out["note"] = ('`ta` = title+abstract, covering the whole corpus; `tab` = additionally includes body sections, differs only on papers that have sections'
                   "(the other papers are the same in both versions), so tab's performance is limited by the coverage of 238 papers; the conclusion must be read together with the coverage."
                   'Disagreement handling per plan §4.3: if it is equivalent to our M4 on the **LLM-F subset**, that claim must be rewritten.')

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    if args.scores_out:
        np.savez_compressed(args.scores_out, row_id=row_id, score_ta=score_ta.astype(np.float32),
                            score_tab=score_tab.astype(np.float32), n_terms=n_terms,
                            **{"%s_%s" % (m, v): score[m][v].astype(np.float32) for m in MODES for v in ("ta", "tab")},
                            label=lab, mask_val=(side == "val"), mask_test=(side == "test"))
    for k in ("ta", "tab"):
        r = out["versions"][k]
        print('[%s] val threshold %.2f | test Acc %.4f AUROC %.4f TPR %.4f FPR %.4f | fake mean score %.4f / real mean score %.4f'
              % (k, r["val_threshold"], r["test_accuracy"], r["test_auroc"], r["test_tpr"], r["test_fpr"],
                 r["score_mean_fake"], r["score_mean_real"]))
        for sk, sv in r["subsets"].items():
            print('     %-12s n=%-5d AUROC %.4f  Acc@threshold %.4f' % (sk, sv["n"], sv["auroc"], sv["accuracy_at_val_thr"]))
    print('--- Word-type sensitivity (test AUROC; see json for orig_concat / orig_llmf) ---')
    for k, v in out["sensitivity_term_type"].items():
        print("  %-18s AUROC %.4f  TPR %.4f  FPR %.4f" % (k, v["test_auroc"], v["test_tpr"], v["test_fpr"]))
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
