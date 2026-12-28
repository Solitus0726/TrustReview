# T4.4/T4.5 第一步：把某一格的变体写进 CSV。
# 口径（用户 2026-09-23 批准）：**逐格替换基评审**——每一格各生成一份 CSV，
# 把该格涉及的基评审行（base_id）的 review 文本换成变体文本；每篇论文仍只有一条被替换
# （allfake_paper 格例外：那格是整篇论文的评审全被替换），因此评审池大小不变、
# 与主图的图结构完全一致。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python t44_make_csv.py --mix ~/trustreview/results/graded_mix.jsonl \
#       --cell block_p10 --csv data/rebu_reviews/dataset0416_rebuttal.csv --out /tmp/t44_block_p10.csv

import argparse
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    recs = []
    for ln in open(args.mix, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("cell") == args.cell:
            recs.append(r)
    if not recs:
        raise SystemExit("graded_mix 里没有格 %s" % args.cell)
    df = pd.read_csv(args.csv)
    n_rows = len(df)
    ids = [int(r["base_id"]) for r in recs]
    bad = [i for i in ids if i < 0 or i >= n_rows]
    if bad:
        raise SystemExit("base_id 越界 %d 个，例如 %s（CSV 行数 %d）" % (len(bad), bad[:5], n_rows))
    if len(set(ids)) != len(ids):
        dup = len(ids) - len(set(ids))
        raise SystemExit("base_id 有重复 %d 个——逐格替换要求每格内一行只出现一次" % dup)

    paper_of = {i: str(df.Paper_id.iat[i]) for i in ids}
    # 断言：变体行确实落在测试侧基评审上（用主图的 row_id→side 映射核对）
    txt = {int(r["base_id"]): str(r["text"]) for r in recs}
    for i, t in txt.items():
        df.iloc[i, df.columns.get_loc("review")] = t
    df.to_csv(args.out, index=False)
    rep = {"cell": args.cell, "n_rows_csv": n_rows, "n_replaced": len(ids),
           "n_papers_touched": len(set(paper_of.values())),
           "csv_out": os.path.abspath(args.out)}
    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    print("格 %s：替换 %d 行（涉及 %d 篇论文）-> %s"
          % (args.cell, len(ids), len(set(paper_of.values())), args.out))


if __name__ == "__main__":
    main()
