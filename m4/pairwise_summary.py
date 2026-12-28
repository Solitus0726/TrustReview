# 配对汇总：读 probe_summary 产出的 JSONL，按"格子 = 标签去掉 _s<seed> 后缀"聚合，
# 再按键的对比打印逐 seed 配对差值与均值，用于多种子、同协议下的结构对比。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python pairwise_summary.py --jsonl /workspace/trustreview/results/matrix-2x2x3.jsonl --comparisons "p400row_2t_res|p400row_3t_res" "..." 

import argparse
import json
import re
from collections import defaultdict

METRICS = [("val_auroc_best", "验证AUROC最好"), ("val_acc_best", "验证acc最好")]


def cell_of(tag):
    return re.sub(r"_s\d+$", "", tag)


def seed_of(tag):
    m = re.search(r"_s(\d+)$", tag)
    return int(m.group(1)) if m else None


def test_auroc(rec):
    rep = rec.get("test_report") or {}
    return rep.get("AUROC")


def test_acc(rec):
    rep = rec.get("test_report") or {}
    return rep.get("Acc")


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def fmt(v, nd=4):
    return "-" if v is None else ("%.*f" % (nd, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--comparisons", nargs="*", default=[], help="形如 A|B，A、B 是格子名")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.jsonl, encoding="utf-8") if l.strip()]
    cells = defaultdict(list)
    for r in recs:
        cells[cell_of(r["tag"])].append(r)

    print("=== 各格子（均值 ± 标准差，n = seed 数）===")
    print("%-22s %3s | %-18s | %-18s | %-16s | %-16s" % ("格子", "n", "验证AUROC最好", "验证acc最好", "测试AUROC", "测试acc"))
    for cell in sorted(cells):
        rs = cells[cell]
        va = [r["val_auroc_best"] for r in rs if r.get("val_auroc_best") is not None]
        ac = [r["val_acc_best"] for r in rs if r.get("val_acc_best") is not None]
        ta = [test_auroc(r) for r in rs if test_auroc(r) is not None]
        tc = [test_acc(r) for r in rs if test_acc(r) is not None]
        print("%-22s %3d | %s ± %-10s | %s ± %-10s | %s ± %-8s | %s ± %-8s" % (
            cell, len(rs), fmt(mean(va)), fmt(std(va)), fmt(mean(ac)), fmt(std(ac)),
            fmt(mean(ta)), fmt(std(ta)), fmt(mean(tc)), fmt(std(tc))))

    if args.comparisons:
        print()
        print("=== 配对比较（同一 seed 相减，A − B）===")
        for comp in args.comparisons:
            a_name, b_name = comp.split("|")
            A = {seed_of(r["tag"]): r for r in cells.get(a_name, [])}
            B = {seed_of(r["tag"]): r for r in cells.get(b_name, [])}
            shared = sorted(set(A) & set(B))
            if not shared:
                print("%s 对 %s：没有共同 seed，跳过" % (a_name, b_name))
                continue
            print("%s 对 %s（共同 seed %s）" % (a_name, b_name, shared))
            for key, label in METRICS + [("test_auroc", "测试AUROC"), ("test_acc", "测试acc")]:
                if key == "test_auroc":
                    d = [test_auroc(A[s]) - test_auroc(B[s]) for s in shared
                         if test_auroc(A[s]) is not None and test_auroc(B[s]) is not None]
                elif key == "test_acc":
                    d = [test_acc(A[s]) - test_acc(B[s]) for s in shared
                         if test_acc(A[s]) is not None and test_acc(B[s]) is not None]
                else:
                    d = [A[s][key] - B[s][key] for s in shared
                         if A[s].get(key) is not None and B[s].get(key) is not None]
                if not d:
                    continue
                n_pos = sum(1 for x in d if x > 0)
                print("   %-12s 逐 seed 差值 %s | 均值 %+.4f | 同号(正) %d/%d" % (
                    label, " ".join("%+.4f" % x for x in d), mean(d), n_pos, len(d)))


if __name__ == "__main__":
    main()
