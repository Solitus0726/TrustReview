# T4.2 长度匹配：**全量冻结协议**（方案 §2.4）。
#   按词数 10 分位分层（在"原始真 vs 拼接假"这一对上分层）、层内 1:1 最近邻匹配（不放回，
#   按 log 词数距离）、**PAIR 行同留同删**（匹配对要么都留要么都丢，绝不留下落单的行）、
#   固定随机种子、每层最小 20 行；**train/val/test 三侧各自独立匹配，不跨划分借用样本**。
# "PAIR" 的含义以小样本阶段已执行的实现为准（length_matched_eval.py 的 pair_mask/matched_indices：
#   每条拼接假配一条未用过的真评审）——即"匹配对"，在 1:1 匹配下同留同删是自动成立的。
#
# 产出（T4.2 的四项交付物）：
#   ① 匹配行的 row_id 清单（给 build_merged_graph.py --row_list 用，供"匹配子集上重训"）
#   ② SMD 表：匹配前后 ORIG 与 CONCAT 的词数标准化均值差（目标 < 0.1）
#   ③ 丢弃行比例、丢弃前后假率变化与来源构成
#   ④ "仅长度"单特征的 AUC（写明正类方向）
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python length_match_full.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --dataset all_2type_paper --out ~/trustreview/results/t42_length_match.json

import argparse
import json
import os
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_BINS = 10
MIN_PER_BIN = 20
PAIR_SOURCES = (("original_review", 0), ("concatenate", 1))


def load_split(dataset):
    # 从图里取每个评审节点的 row_id 与该节点属于哪一侧（掩码）
    glist, _ = dgl.load_graphs("data/%s/graph.bin" % dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    side = np.full(len(row_id), "?", dtype=object)
    for name in ("train", "val", "test"):
        m = g.nodes["review"].data["%s_mask" % name].numpy().astype(bool)
        side[m] = name
    return row_id, side


def smd(a, b):
    # 标准化均值差（合并标准差），a/b 为词数数组
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--row_list_out", default=None, help="匹配行的清单（每行一个 CSV 行号）")
    ap.add_argument("--n_bins", type=int, default=N_BINS)
    ap.add_argument("--min_per_bin", type=int, default=MIN_PER_BIN)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    df["_row_id"] = np.arange(len(df))
    words = np.array([len(str(r).split()) for r in df["review"]], dtype=float)
    src = df["source"].astype(str).to_numpy()
    lab = df["label"].astype(int).to_numpy()
    pid = df["Paper_id"].to_numpy()

    row_id, side = load_split(args.dataset)
    assert np.array_equal(row_id, df["_row_id"].to_numpy()), "图里的 row_id 与 CSV 行号对不上"

    rng = np.random.RandomState(args.seed)
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
           "protocol": {"n_bins": args.n_bins, "min_per_bin": args.min_per_bin, "seed": args.seed,
                        "note": "方案 §2.4 全量冻结协议；三侧各自独立匹配；PAIR 同留同删＝匹配对同留同删"},
           "splits": {}, "matched_rows": {}}

    all_matched = []
    for sp in ("train", "val", "test"):
        idx = np.where(side == sp)[0]
        is_orig = np.array([src[i] == "original_review" and lab[i] == 0 for i in idx])
        is_conc = np.array([src[i] == "concatenate" and lab[i] == 1 for i in idx])
        pair_idx = idx[is_orig | is_conc]
        n_orig, n_conc = int(is_orig.sum()), int(is_conc.sum())

        # 分层：在"这一对"的行上按词数取分位（层边界用这一对的行算）
        w = np.log(np.maximum(words[pair_idx], 1.0))
        edges = np.unique(np.quantile(w, np.linspace(0, 1, args.n_bins + 1)))
        bin_of = np.digitize(w, edges[1:-1], right=False)

        matched, dropped_bins = [], []
        for b in np.unique(bin_of):
            members = pair_idx[bin_of == b]
            o = [i for i in members if src[i] == "original_review" and lab[i] == 0]
            c = [i for i in members if src[i] == "concatenate" and lab[i] == 1]
            if len(o) + len(c) < args.min_per_bin or not o or not c:
                dropped_bins.append({"bin": int(b), "n_rows": int(len(members))})
                continue
            # 贪心最近邻：按 log 词数升序遍历拼接假，各配一条未用过的真评审（不放回）
            wo = {i: np.log(max(words[i], 1.0)) for i in o}
            wc = {i: np.log(max(words[i], 1.0)) for i in c}
            used = set()
            for f in sorted(c, key=lambda i: wc[i]):
                cand = [r for r in o if r not in used]
                if not cand:
                    break
                best = min(cand, key=lambda r: abs(wo[r] - wc[f]))
                used.add(best)
                matched.append((best, f))       # PAIR：同留同删
        kept = sorted([i for pr in matched for i in pr])
        all_matched += kept

        kept_o = [i for i in kept if src[i] == "original_review"]
        kept_c = [i for i in kept if src[i] == "concatenate"]
        rec = {
            "n_rows_in_split": int(len(idx)),
            "n_orig": n_orig, "n_concat": n_conc,
            "n_matched_pairs": len(matched), "n_kept_rows": len(kept),
            "dropped_fraction": round(1.0 - len(kept) / max(1, n_orig + n_conc), 6),
            "fake_rate_before": round(n_conc / max(1, n_orig + n_conc), 6),
            "fake_rate_after": round(len(kept_c) / max(1, len(kept)), 6),
            "source_composition_before": {s: int((src[idx] == s).sum()) for s in ("original_review", "concatenate", "LLM")},
            "source_composition_after": {s: int((src[kept] == s).sum()) for s in ("original_review", "concatenate", "LLM")},
            "smd_before": smd([words[i] for i in pair_idx if src[i] == "original_review"],
                              [words[i] for i in pair_idx if src[i] == "concatenate"]),
            "smd_after": smd([words[i] for i in kept_o], [words[i] for i in kept_c]),
            "word_median_after": {"orig": float(np.median([words[i] for i in kept_o])) if kept_o else None,
                                  "concat": float(np.median([words[i] for i in kept_c])) if kept_c else None},
            "dropped_bins": dropped_bins,
        }
        # 仅长度单特征：匹配**前**（方案 §4.2 要的"仅长度能到多少"）与匹配后各报一次
        pre_o = [i for i in pair_idx if src[i] == "original_review"]
        pre_c = [i for i in pair_idx if src[i] == "concatenate"]
        if pre_o and pre_c:
            y0 = np.r_[np.zeros(len(pre_o)), np.ones(len(pre_c))]
            x0 = np.r_[[words[i] for i in pre_o], [words[i] for i in pre_c]]
            rec["length_only_auc_words_before"] = round(float(roc_auc_score(y0, x0)), 6)
            rec["length_only_auc_neg_words_before"] = round(float(roc_auc_score(y0, -x0)), 6)
        if kept_o and kept_c:
            y = np.r_[np.zeros(len(kept_o)), np.ones(len(kept_c))]
            x_wc = np.r_[[words[i] for i in kept_o], [words[i] for i in kept_c]]
            rec["length_only_auc_words"] = round(float(roc_auc_score(y, x_wc)), 6)
            rec["length_only_auc_neg_words"] = round(float(roc_auc_score(y, -x_wc)), 6)
            rec["length_only_positive_class"] = "1=concatenate（假）；-词数 方向的 AUC 更大即'越短的越可疑'"
        out["splits"][sp] = rec
        out["matched_rows"][sp] = [int(i) for i in kept]
        print("[%s] 行 %d（真 %d / 拼 %d）→ 配对 %d 对、保留 %d 行；丢弃 %.1f%%；SMD %.4f → %.4f；仅长度 AUC %.4f(字数)/%.4f(负字数)"
              % (sp, len(idx), n_orig, n_conc, len(matched), len(kept),
                 100 * rec["dropped_fraction"], rec["smd_before"] or -1, rec["smd_after"] or -1,
                 rec.get("length_only_auc_words", -1), rec.get("length_only_auc_neg_words", -1)))

    out["n_matched_total"] = len(all_matched)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    if args.row_list_out:
        with open(args.row_list_out, "w", encoding="utf-8", newline="\n") as fh:
            for i in sorted(all_matched):
                fh.write("%d\n" % i)
        print("匹配行清单 -> %s（%d 行）" % (args.row_list_out, len(all_matched)))
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
