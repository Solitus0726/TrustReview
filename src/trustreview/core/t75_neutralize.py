# T7.5 template-word removal rewrite: replace the "corpus fingerprint words" in LLM fake reviews with neutral wording and produce a
# A corpus identical line by line to the original CSV except for this replacement, used to test whether the detector is taking a template shortcut.
#
# Fingerprint word definition matches t72_shortcut_audit.py (reproducible): in LLM fake rows, df>=MIN_DF,
# and CamelCase/all-caps words with df==0 in all other rows.
# After replacement, rescan is mandatory: if any fingerprint word remains, the script errors out (no silent pass).
#
# Usage (server, working dir ~/trustreview/proj):
#   python t75_neutralize.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --out data/rebu_reviews/dataset0416_rebuttal_neut.csv --out_json ~/trustreview/out/t75_neut.json

import argparse
import collections
import json
import os
import re

import pandas as pd

TOK = re.compile(r"\b[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b")

# Replace long phrases first, then abbreviations; all replacement terms are neutral and not corpus-specific
PHRASES = [
    ("Hierarchical Contrastive Alignment Module", "hierarchical alignment module"),
    ("Adaptive Cross-Task Reasoning Network", "adaptive reasoning network"),
    ("Sparse Latent Fusion Transformer", "sparse latent fusion model"),
]
SUBS = {
    "HCAM": "the alignment module",
    "ACTRN": "the reasoning network",
    "SLFT": "the fusion model",
    "AdamW": "the optimizer",
    "NeurIPS": "the conference",
    "LibSVM": "the SVM package",
    "GAT": "the graph attention network",
    "TCR": "the consistency representation",
    "VRAM": "the GPU memory",
    "TCNs": "temporal convolutional networks",
    "GLUE": "the benchmark suite",
}


def scan(texts, is_fake_llm, min_df):
    df_fake, df_other = collections.Counter(), collections.Counter()
    for i, t in enumerate(texts):
        tgt = df_fake if is_fake_llm[i] else df_other
        for tok in set(TOK.findall(t)):
            tgt[tok] += 1
    return sorted([t for t, c in df_fake.items() if c >= min_df and df_other[t] == 0],
                  key=lambda t: -df_fake[t]), df_fake


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--min_df", type=int, default=30)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    is_fake_llm = ((df["source"] == "LLM") & (df["label"] == 1)).tolist()
    texts = df["review"].fillna("").astype(str).tolist()

    fps, df_fake = scan(texts, is_fake_llm, a.min_df)
    print('Fingerprint words before replacement: %d: %s' % (len(fps), [(t, df_fake[t]) for t in fps]))
    unknown = [t for t in fps if t not in SUBS]
    if unknown:
        print('!! Fingerprint words with no prepared replacement: %s — stop, fill in the mapping first' % unknown)
        raise SystemExit(2)

    new_texts, n_repl, n_rows = [], collections.Counter(), 0
    for t in texts:
        orig = t
        for p, r in PHRASES:
            if p.lower() in t.lower():
                t = re.sub(re.escape(p), r, t, flags=re.I)
        for k, r in SUBS.items():
            pat = re.compile(r"\b%s\b" % re.escape(k))
            n = len(pat.findall(t))
            if n:
                n_repl[k] += n
                t = pat.sub(r, t)
        if t != orig:
            n_rows += 1
        new_texts.append(t)

    # Rescan: the fingerprint must be cleared.
    fps2, df_fake2 = scan(new_texts, is_fake_llm, a.min_df)
    print('Fingerprint words after replacement: %d: %s' % (len(fps2), [(t, df_fake2[t]) for t in fps2]))

    out = df.copy()
    out["review"] = new_texts
    # Row-by-row check: every column except review must match the original table bit for bit
    diff_cols = [c for c in df.columns if c != "review" and not df[c].equals(out[c])]
    assert not diff_cols, 'Columns other than review were modified: %s' % diff_cols
    assert len(out) == len(df), 'row count changed'
    same_rows = int((df["review"].fillna("").astype(str) == out["review"]).sum())

    out.to_csv(a.out, index=False)
    res = {
        "csv_in": a.csv, "csv_out": a.out, "min_df": a.min_df,
        "fingerprint_before": [[t, int(df_fake[t])] for t in fps],
        "fingerprint_after": [[t, int(df_fake2[t])] for t in fps2],
        "n_rows": int(len(df)), "n_rows_changed": n_rows,
        "n_rows_unchanged": same_rows,
        "replacements": {k: int(v) for k, v in n_repl.items()},
        "n_replacements_total": int(sum(n_repl.values())),
        "note": 'Column by column and row by row identical to the original table except the review column; replacement targets only fingerprint words, without changing labels or sources',
    }
    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    with open(a.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print('Changed %d rows / %d rows total, replaced %d places; wrote %s'
          % (n_rows, len(df), sum(n_repl.values()), a.out))
    if fps2:
        print('!! Fingerprint residue remains after replacement, please check the mapping')
        raise SystemExit(3)
    print('Rescan passed: fingerprint words zeroed')


if __name__ == "__main__":
    main()
