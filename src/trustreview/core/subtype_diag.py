# 分型诊断：把测试集按来源拆成 ORIG / CONCAT / LLM真 / LLM假，分别算每个臂的 AUROC，
# 用来判断"某个臂的提升"是来自一致性（ORIG vs CONCAT）还是来自"像不像模型写的"（LLM 内部对比）。
# 用法（服务器，工作目录 ~/trustreview/proj）：python subtype_diag.py --jsonl /workspace/trustreview/results/gate3-arms.jsonl

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
PAPER_LIST = "/workspace/trustreview/results/small400-sample.txt"


def subtypes():
    df = pd.read_csv(CSV)
    df["Paper_id"] = df.Paper_id.astype(str)
    wanted = [l.strip() for l in open(PAPER_LIST, encoding="utf-8") if l.strip()]
    sub = df[df.Paper_id.isin(wanted)]
    kind = np.where(sub.label.to_numpy() == 0,
                    np.where(sub.source.to_numpy() == "LLM", "LLM真", "ORIG"),
                    np.where(sub.source.to_numpy() == "LLM", "LLM假", "CONCAT"))
    return dict(zip(sub.index.to_numpy().astype(np.int64).tolist(), kind.tolist()))


def load_run(run_dir):
    z = np.load(Path(run_dir) / "test_predictions.npz", allow_pickle=False)
    key = "node_id" if "node_id" in z.keys() else "nid"
    return z[key].astype(np.int64), z["prob"][:, 1].astype(np.float64), z["label"].astype(np.int64)


PAIRS = [("ORIG", "CONCAT"), ("ORIG", "LLM假"), ("LLM真", "LLM假"), ("CONCAT", "LLM假")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--arms", nargs="*", default=["W0", "W1f", "W1", "W4", "W12f", "W13f"])
    args = ap.parse_args()

    kind = subtypes()
    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8") if l.strip()]
    by = defaultdict(dict)
    for d in rows:
        tag = d["tag"]
        if "_s" not in tag:
            continue
        arm, seed = tag.rsplit("_s", 1)
        by[arm][seed] = d["run_dir"]

    # 把图里的评审 id 映射回 CSV 行号：meta.json 的 review_row_ids 与图内评审 id 同序
    meta = json.loads(Path("data/tune400_2type_paper/meta.json").read_text(encoding="utf-8"))
    rid = meta["review_row_ids"]
    nid2row = {i: int(r) for i, r in enumerate(rid)}

    for arm in args.arms:
        if arm not in by:
            continue
        print("=== %s ===" % arm)
        for pair in PAIRS:
            vals = []
            for seed in sorted(by[arm]):
                nid, prob, label = load_run(by[arm][seed])
                rows_csv = np.array([nid2row[int(i)] for i in nid])
                kk = np.array([kind[r] for r in rows_csv])
                m = np.isin(kk, pair)
                if m.sum() < 5 or len(np.unique(label[m])) < 2:
                    continue
                vals.append(roc_auc_score(label[m], prob[m]))
            if vals:
                print("   %-16s 测试 AUROC 均值 %.4f（逐 seed %s，n=%d 行）" % (
                    "%s vs %s" % pair, float(np.mean(vals)), " ".join("%.4f" % v for v in vals), int(m.sum())))
        print()


if __name__ == "__main__":
    main()
