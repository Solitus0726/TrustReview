# T5.3 廉价事实核查对照（方案 §4.2 的"廉价事实核查"一行）。
# 规格（照抄方案）：
#   * 技术词 = 论文侧语料 IDF **高于中位数**的词 + 连续大写/驼峰/含数字的模型名式 token；
#   * 在论文侧文本里做**精确与去复数匹配**（token 级精确，外加 s/es/ies 去复数变体）；
#   * 分数 = **未命中词数 / 技术词总数**（越大越可疑；无技术词的行记 0 并单独计数）；
#   * 两个版本：`ta` = title+abstract（覆盖全库）；`tab` = title+abstract+正文章节
#     （只覆盖有章节的论文，覆盖率必须一并报）；
#   * 阈值在**验证集**上定（0.05–0.95 网格取准确率最高），**测试集只评一次**；
#   * 产出逐行分数，供 T2.3 第 9 条确认性对比（M4 vs 廉价事实核查）做配对 bootstrap。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    # 精确 + 去复数（方案 §4.2 明确要求"精确与去复数匹配"）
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
    # 正文章节：剔除 abstract/references/... （与 build_merged_graph、t47 同规则）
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
    assert np.array_equal(row_id, np.arange(len(row_id))), "图里评审节点下标与 CSV 行号不一致"
    side = np.full(len(row_id), "?", dtype=object)
    for nm in ("train", "val", "test"):
        side[g.nodes["review"].data["%s_mask" % nm].numpy().astype(bool)] = nm

    # 论文侧语料的 IDF（以论文为单位，title+abstract）
    first = df.drop_duplicates("Paper_id")
    docs = (first["title"].fillna("").astype(str) + " " + first["abstract"].fillna("").astype(str)).tolist()
    dfcount = Counter()
    for t in docs:
        dfcount.update({w.lower() for w in WORD.findall(t)})
    N = len(docs)
    idf = {w: float(np.log(N / (1 + c))) for w, c in dfcount.items()}
    thr = float(np.quantile(list(idf.values()), args.idf_quantile))

    def tech_terms_typed(text):
        # 按词型分开返回，供敏感性用：模型名式（驼峰/全大写/含数字）与 IDF 词（按分位阈值）。
        # 必须分开看——IDF 分布的中位数落在 df≈1 上，所以"高出中位数"实际上≈"只在 1 篇论文里出现过"，
        # 这个定义可能退化；只报合并口径会让人以为基线本来就这么弱（T4.7 踩过同类坑）。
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
    print("论文 %d 篇；正文章节覆盖 %d 篇；IDF 阈值 %.4f（分位 %.2f）" % (N, len(body), thr, args.idf_quantile))

    # 每篇论文的 token 集：ta = title+abstract；tab = 再加正文章节（没有章节的论文等同 ta）
    tok_ta, tok_tab = {}, {}
    for _, r in first.iterrows():
        p = r["Paper_id"]
        ta = token_set(str(r["title"]) + " " + str(r["abstract"]))
        tok_ta[p] = ta
        tok_tab[p] = ta | token_set(body[p]) if p in body else ta

    n = len(df)
    # 逐行算三种词型口径的未命中数：combined（方案口径）、model_like（只要模型名式）、idf_only（只要 IDF 词）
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
    print("逐行打分完成；无技术词的行 %d（占 %.4f），其分数记 0" % (int((n_terms == 0).sum()),
                                                     float((n_terms == 0).mean())))
    for m in MODES:
        print("  词型 %-11s 有词的行 %d，每条中位词数 %.0f"
              % (m, int((n_terms_by_mode[m] > 0).sum()), float(np.median(n_terms_by_mode[m][n_terms_by_mode[m] > 0])) if (n_terms_by_mode[m] > 0).any() else 0))

    def val_thr(s):
        m = side == "val"
        cand = np.linspace(0.0, 1.0, 101)
        accs = [accuracy_score(lab[m], (s[m] >= t).astype(int)) for t in cand]
        return float(cand[int(np.argmax(accs))])

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "spec": "方案 §4.2：技术词 = 论文侧 IDF 高于中位数的词 + 连续大写/驼峰/含数字 token；"
                   "精确与去复数匹配；分数 = 未命中词数 / 技术词总数；阈值在验证集定；测试集只评一次",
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
        # 分型子集：与 T4.9 / T2.2 的口径一致（正类 = 后者）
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
    # 敏感性：词型口径（方案口径 vs 只要模型名式 vs 只要 IDF 词）。IDF 中位数落在 df≈1 上，
    # "高出中位数"≈"只在 1 篇论文里出现过"，因此必须给这两列，否则无法判断基线弱是不是定义造成的。
    out["sensitivity_term_type"] = {
        "%s|%s" % (m, v): {k: val for k, val in evaluate("%s|%s" % (m, v), score[m][v]).items()
                           if k in ("val_threshold", "test_accuracy", "test_auroc", "test_tpr", "test_fpr")}
        for m in MODES for v in ("ta", "tab")}
    out["sensitivity_note"] = ("`model_like` 只保留驼峰/全大写/含数字 token（即 LLM 被要求编造的"
                               "'方法/模块名'），`idf_only` 只保留 IDF 高于中位数的词；两列都只是诊断，"
                               "方案口径是 `combined`。中位 IDF 对应的文档频率一并记在 idf_df_at_threshold。")
    out["idf_median_df"] = float(np.median([c for c in dfcount.values()]))
    out["note"] = ("`ta` = title+abstract，覆盖全库；`tab` = 再加正文章节，只在有章节的论文上有区别"
                   "（其余论文两版相同），所以 tab 的成绩被 238 篇的覆盖限制，结论要连覆盖率一起读。"
                   "分歧处理按方案 §4.3：若它在 **LLM-F 子集**上与我们的 M4 等效，那条主张要改写。")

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
        print("[%s] val 阈值 %.2f | 测试 Acc %.4f AUROC %.4f TPR %.4f FPR %.4f | 假均分 %.4f / 真均分 %.4f"
              % (k, r["val_threshold"], r["test_accuracy"], r["test_auroc"], r["test_tpr"], r["test_fpr"],
                 r["score_mean_fake"], r["score_mean_real"]))
        for sk, sv in r["subsets"].items():
            print("     %-12s n=%-5d AUROC %.4f  Acc@阈值 %.4f" % (sk, sv["n"], sv["auroc"], sv["accuracy_at_val_thr"]))
    print("--- 词型敏感性（测试 AUROC；orig_concat / orig_llmf 见 json）---")
    for k, v in out["sensitivity_term_type"].items():
        print("  %-18s AUROC %.4f  TPR %.4f  FPR %.4f" % (k, v["test_auroc"], v["test_tpr"], v["test_fpr"]))
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
