# T4.7 全文命中率体检（方案 §5 的 T4.7，依赖 T1.3）。
# 量两件事（只在**有正文章节**的论文上可算，覆盖率必须一并报）：
#  ① LLM 假评审里"编造的模块/方法名"在论文正文里的命中率 —— 提示词要求 LLM "编造 2–4 个论文里不存在的方法/模块名"，
#     若这些名字在正文里也几乎不出现，说明它们确实是编造的、不是被摘要漏掉的真实模块。
#     同时报"在 title+abstract 里"的命中率作对照。
#  ② 真评审提到的技术名词里，**正文有而摘要没有**的比例 —— 这一项非零即说明
#     "只按 title+abstract 判一致性"会把真实存在的术语判成"论文里没有"，即**摘要级一致性的构造性假阳性**。
# 技术词定义沿用方案 §4.2：连续大写/驼峰 token、含数字的模型名式 token，以及论文侧 IDF 高于中位数的词。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    # 论文正文：按章节原始顺序拼接，剔除 abstract/references/... 的章节（与 build_merged_graph 同规则）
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
    print("正文章节：%d 篇" % len(body))

    # 论文侧语料（title+abstract）的词频，用于挑 IDF 高的技术词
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
        # 按词型分开返回：模型名式（驼峰/全大写/含数字）与 IDF 高频词。
        # 必须分开统计——LLM 编造的"模块名"是模型名式的；IDF 高频词里有很多是领域常用词，
        # 它们本来就可能出现在论文里，混在一起会把命中率抬得虚高（第一版就是这么错的：0.3679）。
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

    # ①② 只在有正文的论文上算
    have = set(body)
    res = {"n_section_papers": len(body), "n_total_papers": int(df.Paper_id.nunique())}

    # ① LLM 假评审编造的模块名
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
        # 关键派生量：在"摘要里没有"的 token 里，还有多少在正文里也没有（＝真正的编造）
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
        "note": "技术词定义见方案 §4.2。**模型名式**（驼峰/全大写/含数字）才是 LLM 被要求编造的"
                "'方法/模块名'；IDF 高频词里多领域常用词，命中率天然高，两者必须分开看。"
                "正文章节只覆盖部分论文，本项只在有正文的论文上算",
        "sample_missing_model_like_terms": examples}

    # ② 真评审提到"正文有而摘要无"的技术名词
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
        "note": "非零即说明'只按 title+abstract 判一致性'会把真实存在的术语判成论文里没有，"
                "属摘要级一致性的构造性假阳性，要写进局限"}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"created_at": datetime.now().isoformat(timespec="seconds"), **res}, fh,
                  ensure_ascii=False, indent=2)
        fh.write("\n")
    L = res["llm_fabricated_modules"]
    R = res["real_reviews_body_only_terms"]
    print("① LLM 假评审 %d 条（%d 条抽到技术词，中位 %s 个/条）：命中率 摘要 %.4f / 正文 %.4f"
          % (L["n_reviews"], L["n_reviews_with_terms"], L["terms_per_review_median"],
             L["hit_rate_in_title_abstract"] or -1, L["hit_rate_in_fulltext"] or -1))
    print("② 真评审 %d 条（%d 条抽到技术词）：含'正文有而摘要无'术语的占 %.4f；这类词平均占比 %.4f"
          % (R["n_reviews"], R["n_reviews_with_terms"], R["share_of_reviews"] or -1,
             R["mean_share_of_terms_body_only"] or -1))
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
