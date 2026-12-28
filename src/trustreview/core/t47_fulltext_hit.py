# T4.7 full-text hit rate check (T4.7 in plan §5, depends on T1.3).
# Measure two things (computable only on papers with body sections; coverage must be reported alongside):
# 1 Hit rate in the paper body of "fabricated module/method names" from the LLM fake-review task: the prompt asks the LLM to "fabricate 2, 4 method/module names that do not exist in the paper",
# If these names barely appear in the body text either, they are fabricated rather than real modules missed by the summary.
# Also report the hit rate "in title+abstract" as a control.
# 2 Among technical terms mentioned by real reviewers, the proportion that appear in the body but not in the abstract. Any nonzero value here shows that
# Judging consistency from title+abstract alone marks real terms as "not in the paper", i.e. a constructive false positive of abstract-level consistency.
# Technical term definition follows plan §4.2: consecutive uppercase/camelCase tokens, model-name style tokens containing digits, and words whose paper-side IDF is above the median.
# Usage (server, working dir ~/trustreview/proj):
#   python t47_fulltext_hit.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --sections data/sections/sections.jsonl --out ~/trustreview/results/t47_fulltext.json

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

HEAD_NUM = re.compile(r"^[\d.]+\s*")
DROP_HEAD = re.compile(r"^(references|bibliography|acknowledg|appendix|supplement)")
ABSTRACT_HEAD = re.compile(r"^abstract\b")
CAMEL = re.compile(r"\b(?:[A-Z][a-z0-9]+){2,}\b")
ACRONYM = re.compile(r"\b[A-Z]{2,}[0-9]*\b")
WITHNUM = re.compile(r"\b[A-Za-z][A-Za-z\-]*[0-9][A-Za-z0-9\-]*\b")
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


def load_body(path):
    # Paper body: concatenate sections in original order, dropping sections matching abstract/references/... (same rule as build_merged_graph)
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        parts = []
        for sec in rec.get("sections", []):
            norm = HEAD_NUM.sub("", str(sec.get("title", "")).strip()).strip().lower()
            if ABSTRACT_HEAD.match(norm) or DROP_HEAD.match(norm):
                continue
            t = str(sec.get("text", "")).strip()
            if t:
                parts.append(t)
        if parts:
            out[rec["paper_id"]] = " ".join(parts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sections", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--idf_quantile", type=float, default=0.5)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    body = load_body(args.sections)
    print('Main-text sections: %d papers' % len(body))

    # Word frequencies of the paper-side corpus (title+abstract), used to pick high-IDF technical terms
    docs = (df.drop_duplicates("Paper_id")["title"].fillna("").astype(str) + " " +
            df.drop_duplicates("Paper_id")["abstract"].fillna("").astype(str))
    tok_docs = [Counter(w.lower() for w in WORD.findall(t)) for t in docs]
    dfcount = Counter()
    for c in tok_docs:
        dfcount.update(c.keys())
    N = len(tok_docs)
    idf = {w: float(np.log(N / (1 + c))) for w, c in dfcount.items()}
    thr = float(np.quantile(list(idf.values()), args.idf_quantile))

    def tech_terms_typed(text):
        # Return separately by word type: model-name style (camelCase/all caps/contains digits) and high-frequency IDF words.
        # Must be counted separately: the "module names" fabricated by the LLM are model-name style; many high-IDF words are common domain terms,
        # They may already appear in the paper; mixing them in inflates the hit rate (the first version made exactly this mistake: 0.3679).
        model_like, idf_words = set(), set()
        for rx in (CAMEL, ACRONYM, WITHNUM):
            model_like |= {m for m in rx.findall(str(text))}
        for w in WORD.findall(str(text)):
            lw = w.lower()
            if idf.get(lw, 0.0) >= thr and len(lw) >= 4:
                idf_words.add(lw)
        return model_like, idf_words

    def tech_terms(text):
        ml, iw = tech_terms_typed(text)
        return ml | iw

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", str(s).lower())

    # 12 Computed only on papers that have a body text
    have = set(body)
    res = {"n_section_papers": len(body), "n_total_papers": int(df.Paper_id.nunique())}

    # 1 module names fabricated by LLM fake reviews
    llmf = df[(df.source == "LLM") & (df.label == 1) & (df.Paper_id.isin(have))]
    paper_abs, paper_body = {}, {}
    for p in llmf.Paper_id.unique():
        row = df[df.Paper_id == p].iloc[0]
        paper_abs[p] = norm(str(row["title"]) + " " + str(row["abstract"]))
        paper_body[p] = paper_abs[p] + " " + norm(body.get(p, ""))
    tot_abs = tot_body = hit_abs = hit_body = 0
    by_type = {"model_like": {"n": 0, "hit_abs": 0, "hit_body": 0},
               "idf_word": {"n": 0, "hit_abs": 0, "hit_body": 0}}
    n_terms = []
    examples = []
    for _, r in llmf.iterrows():
        ml, iw = tech_terms_typed(r["review"])
        if not (ml or iw):
            continue
        n_terms.append(len(ml) + len(iw))
        a, b = paper_abs[r.Paper_id], paper_body[r.Paper_id]
        for kind, terms in (("model_like", ml), ("idf_word", iw)):
            for t in terms:
                nt = norm(t)
                if not nt:
                    continue
                tot_abs += 1
                tot_body += 1
                ha, hb = nt in a, nt in b
                hit_abs += int(ha)
                hit_body += int(hb)
                by_type[kind]["n"] += 1
                by_type[kind]["hit_abs"] += int(ha)
                by_type[kind]["hit_body"] += int(hb)
                if len(examples) < 15 and kind == "model_like" and not hb:
                    examples.append({"term": t, "paper": r.Paper_id})
    for k in by_type:
        d = by_type[k]
        d["hit_rate_in_title_abstract"] = round(d["hit_abs"] / d["n"], 6) if d["n"] else None
        d["hit_rate_in_fulltext"] = round(d["hit_body"] / d["n"], 6) if d["n"] else None
        # Key derived quantity: among tokens "not in the abstract", how many are also not in the body (= true fabrication)
        not_abs = d["n"] - d["hit_abs"]
        not_body = d["n"] - d["hit_body"]
        d["n_not_in_abstract"] = not_abs
        d["n_absent_from_whole_paper"] = not_body
        d["share_of_not_in_abstract_absent_from_fulltext"] = (
            round(not_body / not_abs, 6) if not_abs else None)
        d.pop("hit_abs"); d.pop("hit_body")
    res["llm_fabricated_modules"] = {
        "n_reviews": int(len(llmf)), "n_reviews_with_terms": int(len(n_terms)),
        "terms_per_review_median": float(np.median(n_terms)) if n_terms else None,
        "n_terms_total": int(tot_body),
        "hit_rate_in_title_abstract": round(hit_abs / tot_abs, 6) if tot_abs else None,
        "hit_rate_in_fulltext": round(hit_body / tot_body, 6) if tot_body else None,
        "by_term_type": by_type,
        "note": 'Technical term definitions are in plan §4.2. Only **model-name style** (camel case / all caps / containing digits) is what the LLM is asked to fabricate'
                "'method/module name'; among high-IDF words are many common words across domains, so the hit rate is naturally high; the two must be viewed separately."
                'The main-text sections cover only some papers; this item is computed only on papers with main text',
        "sample_missing_model_like_terms": examples}

    # 2 Technical terms mentioned by real reviewers that appear in the body but not in the abstract
    orig = df[(df.source == "original_review") & (df.label == 0) & (df.Paper_id.isin(have))]
    n_rev = 0
    n_with_body_only = 0
    body_only_terms = Counter()
    fracs = []
    for _, r in orig.iterrows():
        terms = tech_terms(r["review"])
        if not terms:
            continue
        n_rev += 1
        a, b = paper_abs[r.Paper_id], paper_body[r.Paper_id]
        bo = [t for t in terms if norm(t) and norm(t) not in a and norm(t) in b]
        fracs.append(len(bo) / len(terms))
        if bo:
            n_with_body_only += 1
            body_only_terms.update(bo[:5])
    res["real_reviews_body_only_terms"] = {
        "n_reviews": int(len(orig)), "n_reviews_with_terms": int(n_rev),
        "n_reviews_with_body_only_term": int(n_with_body_only),
        "share_of_reviews": round(n_with_body_only / n_rev, 6) if n_rev else None,
        "mean_share_of_terms_body_only": round(float(np.mean(fracs)), 6) if fracs else None,
        "top_terms": body_only_terms.most_common(15),
        "note": "Non-zero means that 'judging consistency only by title+abstract' would judge genuinely existing terms as absent from the paper,"
                'a constructive false positive of abstract-level consistency; must be written into limitations'}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"created_at": datetime.now().isoformat(timespec="seconds"), **res}, fh,
                  ensure_ascii=False, indent=2)
        fh.write("\n")
    L = res["llm_fabricated_modules"]
    R = res["real_reviews_body_only_terms"]
    print('1 LLM fake reviews %d (technical words sampled in %d; median %s per review): hit rate abstract %.4f / body %.4f'
          % (L["n_reviews"], L["n_reviews_with_terms"], L["terms_per_review_median"],
             L["hit_rate_in_title_abstract"] or -1, L["hit_rate_in_fulltext"] or -1))
    print("2 Real reviews %d (technical words sampled in %d): share containing terms 'present in body but absent from abstract' %.4f; average share of such words %.4f"
          % (R["n_reviews"], R["n_reviews_with_terms"], R["share_of_reviews"] or -1,
             R["mean_share_of_terms_body_only"] or -1))
    print('Write out %s' % args.out)


if __name__ == "__main__":
    main()
