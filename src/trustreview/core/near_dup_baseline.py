# T5.4 近重复检索对照（方案 §4.2 的"跨语料近重复检索"一行）。
# 规格（照抄方案）：
#   * 对每条评审算它与**其他论文**全部评审的最大 TF-IDF 余弦（`maxcos`），以该最大值作分数；
#   * 另报 **8-gram Jaccard** 版本（`maxjac`）；
#   * 阈值都在**验证集**上定，测试集只评一次；
#   * 方案另要求：既有特征列 `dup8` 以前只出现在 S5 的四列组合里，**这次要当独立检测器报一次**
#     —— 注意那是**篇内** 8-gram 重复，与上面的跨论文版本不是一回事，两个都报。
# 分词口径与 `make_feature_arms.py` / `edge_weight.py` 完全一致（直接 import 复用，避免口径漂移）。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python near_dup_baseline.py --csv data/rebu_reviews/dataset0416_rebuttal.csv \
#       --dataset all_2type_paper --feat data/arm_weights/feat_all.npz \
#       --out ~/trustreview/results/t54_neardup.json --scores_out ~/trustreview/results/t54_neardup_scores.npz

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from datetime import datetime

import dgl
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import normalize

import make_feature_arms as MFA   # 复用 content_words / ngrams / DUP_N，保证与既有列同口径

PAIRS = {"orig_concat": ("original_review", "concatenate"),
         "orig_llmf": ("original_review", "LLM"),
         "llmr_llmf": ("LLM", "LLM")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--feat", default="", help="既有特征 npz（用来把 dup8 当独立检测器报一次）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores_out", default="")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["Paper_id"] = df.Paper_id.astype(str)
    lab = df["label"].astype(int).to_numpy()
    src = df["source"].astype(str).to_numpy()
    pap = df.Paper_id.to_numpy()
    texts = df["review"].fillna("").astype(str).tolist()
    n = len(df)

    glist, _ = dgl.load_graphs("data/%s/graph.bin" % args.dataset)
    g = glist[0]
    row_id = g.nodes["review"].data["row_id"].numpy().astype(np.int64)
    assert np.array_equal(row_id, np.arange(len(row_id))), "图里评审节点下标与 CSV 行号不一致"
    side = np.full(len(row_id), "?", dtype=object)
    for nm in ("train", "val", "test"):
        side[g.nodes["review"].data["%s_mask" % nm].numpy().astype(bool)] = nm
    print("行 %d；论文 %d；侧别 %s" % (n, df.Paper_id.nunique(),
                                     {s: int((side == s).sum()) for s in ("train", "val", "test")}))

    # ---- 版本一：跨论文最大 TF-IDF 余弦 ----
    t0 = time.time()
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)
    X = normalize(vec.fit_transform(texts))
    print("TF-IDF 矩阵 %s（词表 %d），%.1f 秒" % (X.shape, X.shape[1], time.time() - t0))
    maxcos = np.zeros(n)
    t0 = time.time()
    for s in range(0, n, args.chunk):
        e = min(n, s + args.chunk)
        sim = (X[s:e] @ X.T).toarray()
        sim[pap[s:e, None] == pap[None, :]] = -1.0     # 排除同论文（含自己）
        maxcos[s:e] = sim.max(axis=1)
        if (s // args.chunk) % 10 == 0:
            print("  maxcos %d/%d（%.1f 秒）" % (e, n, time.time() - t0), flush=True)
    print("maxcos 完成，%.1f 秒" % (time.time() - t0))

    # ---- 版本二：跨论文最大 8-gram Jaccard ----
    t0 = time.time()
    grams = [set(" ".join(t) for t in MFA.ngrams(MFA.content_words(x), MFA.DUP_N)) for x in texts]
    index = defaultdict(list)
    for i, gs in enumerate(grams):
        for gm in gs:
            index[gm].append(i)
    print("8-gram：%d 条评审、去重后 %d 个 gram，建索引 %.1f 秒"
          % (n, len(index), time.time() - t0))
    maxjac = np.zeros(n)
    t0 = time.time()
    for a in range(n):
        cnt = Counter()
        pa = pap[a]
        for gm in grams[a]:
            for b in index[gm]:
                if pap[b] != pa:
                    cnt[b] += 1
        if cnt:
            la = len(grams[a])
            maxjac[a] = max(c / (la + len(grams[b]) - c) for b, c in cnt.items())
        if a % 2000 == 0:
            print("  maxjac %d/%d（%.1f 秒）" % (a, n, time.time() - t0), flush=True)
    print("maxjac 完成，%.1f 秒" % (time.time() - t0))

    def val_thr(s):
        m = side == "val"
        cand = np.linspace(float(s[m].min()), float(s[m].max()), 101)
        accs = [accuracy_score(lab[m], (s[m] >= t).astype(int)) for t in cand]
        return float(cand[int(np.argmax(accs))])

    def evaluate(name, s, note=""):
        vthr = val_thr(s)
        mte = side == "test"
        rec = {"val_threshold": round(vthr, 6), "note": note,
               "test_accuracy": round(float(accuracy_score(lab[mte], (s[mte] >= vthr).astype(int))), 6),
               "test_auroc": round(float(roc_auc_score(lab[mte], s[mte])), 6),
               "test_tpr": round(float(((s[mte] >= vthr) & (lab[mte] == 1)).sum() / max(1, (lab[mte] == 1).sum())), 6),
               "test_fpr": round(float(((s[mte] >= vthr) & (lab[mte] == 0)).sum() / max(1, (lab[mte] == 0).sum())), 6),
               "score_mean_fake": round(float(s[mte][lab[mte] == 1].mean()), 6),
               "score_mean_real": round(float(s[mte][lab[mte] == 0].mean()), 6),
               "subsets": {}}
        for k, (a, b) in PAIRS.items():
            m = mte & (src == "LLM") if k == "llmr_llmf" else mte & ((src == a) | (src == b))
            y = (src[m] == b).astype(int)
            if len(np.unique(y)) < 2:
                continue
            rec["subsets"][k] = {"n": int(m.sum()), "positive": b,
                                 "auroc": round(float(roc_auc_score(y, s[m])), 6),
                                 "accuracy_at_val_thr": round(float(accuracy_score(y, (s[m] >= vthr).astype(int))), 6)}
        return rec

    out = {"created_at": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset, "n_rows": n,
           "spec": "方案 §4.2：跨论文最大 TF-IDF 余弦（另报 8-gram Jaccard）；阈值在验证集定；"
                   "另把既有特征列 dup8（篇内 8-gram 重复）当独立检测器报一次",
           "tokenizer": "复用 make_feature_arms.content_words / ngrams（WORD=[a-z][a-z\\-]{2,} 去英文停用词，n=8）",
           "tfidf": "TfidfVectorizer(stop_words=english, sublinear_tf=True, min_df=2) 在**全部评审**上拟合（跨语料检索，非训练侧拟合）",
           "detectors": {}}

    out["detectors"]["maxcos"] = evaluate("maxcos", maxcos, "与其他论文全部评审的最大 TF-IDF 余弦")
    out["detectors"]["maxjac"] = evaluate("maxjac", maxjac, "与其他论文全部评审的最大 8-gram Jaccard")

    # 既有特征列 dup8 / dup8_raw 当独立检测器
    if args.feat and os.path.exists(args.feat):
        z = np.load(args.feat, allow_pickle=False)
        fid = z["row_id"].astype(np.int64)
        pos = {int(r): i for i, r in enumerate(fid)}
        order = np.array([pos[i] for i in range(n)])
        for col in ("dup8", "dup8_raw"):
            if col in z.files:
                out["detectors"][col] = evaluate(
                    col, z[col].astype(np.float64)[order],
                    "既有特征列（**篇内** 8-gram 重复，" + ("论文内 z 版" if col == "dup8" else "原始比例") + "）")
    else:
        out["detectors"]["dup8"] = {"status": "未提供 --feat，无法评估"}

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    if args.scores_out:
        np.savez_compressed(args.scores_out, row_id=row_id, maxcos=maxcos.astype(np.float32),
                            maxjac=maxjac.astype(np.float32), label=lab,
                            mask_val=(side == "val"), mask_test=(side == "test"))
    for k, v in out["detectors"].items():
        if "test_auroc" not in v:
            print("[%s] %s" % (k, v.get("status", "-")))
            continue
        print("[%-10s] val 阈值 %.4f | 测试 Acc %.4f AUROC %.4f TPR %.4f FPR %.4f"
              % (k, v["val_threshold"], v["test_accuracy"], v["test_auroc"], v["test_tpr"], v["test_fpr"]))
        for sk, sv in v["subsets"].items():
            print("             %-12s n=%-5d AUROC %.4f" % (sk, sv["n"], sv["auroc"]))
    print("写出 %s" % args.out)


if __name__ == "__main__":
    main()
