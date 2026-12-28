# T7.2 定性案例候选池抽取：M4（run 18, seed 3）在测试集上的逐行分数 + 论文/评审文本
# 输出 JSON 回本地，由人工/审计逐条核「哪条论断对不上论文哪一处」
# 用法：python t72_cases.py --run_dir <run 目录> --out <json> [--per_cell N]

import argparse
import json
import os

import numpy as np
import pandas as pd

CSV = os.path.expanduser("~/trustreview/proj/data/rebu_reviews/dataset0416_rebuttal.csv")


def trim(s, n):
    s = "" if s is None else str(s)
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " …"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_cell", type=int, default=6)
    ap.add_argument("--text_cap", type=int, default=2600)
    a = ap.parse_args()

    df = pd.read_csv(CSV)
    d = np.load(os.path.join(a.run_dir, "test_predictions.npz"))
    node_id, prob, label = d["node_id"], d["prob"][:, 1], d["label"]
    print("test nodes", len(node_id), "target_ntype", d["target_ntype"])

    # 不变式：评审节点下标 == CSV 行号（P6 已验证 row_id == arange）
    assert node_id.max() < len(df), "node_id 越界，行号映射不成立"
    sub = df.iloc[node_id].copy()
    sub["prob_fake"] = prob
    sub["y"] = label
    # 与 CSV 自带 label 逐位核对，确认映射无误
    mism = int((sub["label"].values != label).sum())
    print("label 与 CSV 不一致数 =", mism)
    assert mism == 0, "行号映射与 CSV 标签对不上，停止"

    pool = []
    for src in ["LLM", "concatenate", "original_review"]:
        for y in [1, 0]:
            m = sub[(sub["source"] == src) & (sub["y"] == y)].sort_values("prob_fake", ascending=False)
            if src == "original_review" and y == 1:
                continue  # 原始评审没有假标签
            head = m.head(a.per_cell)
            tail = m.tail(a.per_cell)
            sel = pd.concat([head, tail]).drop_duplicates(subset=["Paper_id", "review"])
            for _, r in sel.iterrows():
                pool.append({
                    "row_id": int(r.name),
                    "paper_id": str(r["Paper_id"]),
                    "source": str(r["source"]),
                    "y_true": int(r["y"]),
                    "prob_fake": round(float(r["prob_fake"]), 4),
                    "file_source": str(r.get("file_source", "")),
                    "title": trim(r["title"], 300),
                    "abstract": trim(r["abstract"], 1400),
                    "review": trim(r["review"], a.text_cap),
                })
    out = {"run_dir": a.run_dir, "csv": CSV, "n_pool": len(pool), "pool": pool}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("写出", a.out, len(pool), "条候选")
    from collections import Counter
    print(Counter((p["source"], p["y_true"]) for p in pool))


if __name__ == "__main__":
    main()
