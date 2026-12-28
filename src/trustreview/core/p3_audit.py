# P3 完整性对账：方案的逐项配置 vs 实际 run 总表；并核算实际 GPU 小时
# 只读 run 总表，不训练。用法（本机）：
#   python p3_audit.py --index "../results/p3_run_index_full.tsv"

import argparse
import csv
import os
from collections import defaultdict

# 方案 §5.2 / T3.5 要求的配置 → 期望 seed 数。键是 index 里的 (dataset, arm) 或 (dataset, cols) 特征
EXPECT = [
    # (任务, 说明, 期望 config 数, 每 config seed 数, 匹配方式, 匹配值)
    ("T3.1 A组", "A2 gap", 3, ("cols", "gap")),
    ("T3.1 A组", "A3 halfsim", 3, ("cols", "halfsim")),
    ("T3.1 A组", "A5 z+gap", 3, ("cols", "z,gap")),
    ("T3.1 A组", "A6 z+halfsim", 3, ("cols", "z,halfsim")),
    ("T3.1 A组", "A7 两套切点不含 z", 3, ("cols", "gap_q1,halfsim_q1,gap_q3,halfsim_q3")),
    ("T3.1 B组", "M4 当边权", 3, ("arm", "M0|ew=w_M4.npz")),
    ("T3.1 B组", "两路同开", 3, ("arm", "M4|ew=w_M4.npz")),
    ("T3.1 E组", "z+oddgap", 3, ("cols", "z,oddgap")),
    ("T3.1 E组", "z+gap+halfsim+spread", 3, ("cols", "z,gap,halfsim,spread")),
    ("T3.1 E组", "三套切点", 3, ("cols", "z,gap,halfsim,gap_q1,halfsim_q1,gap_q3,halfsim_q3")),
    ("T3.1 E组", "句粒度", 3, ("ds_cols", "all_2type_paper|feat_all_sent.npz|z,gap,halfsim")),
    ("T3.1 E组", "gap_med", 3, ("cols", "z,gap_med,halfsim_med")),
    ("T3.1 E组", "gap_min", 3, ("cols", "z,gap_min,halfsim_min")),
    ("T3.2 C组", "三类图+残差", 5, ("arm", "M0|3t")),
    ("T3.2 C组", "三类图+无残差", 5, ("arm", "M0|3t|nores")),
    ("T3.2 C组", "两类图+无残差", 5, ("arm", "M0|nores")),
    ("T3.2 C组", "同构 GCN", 5, ("arm", "M0|GCN")),
    ("T3.2 C组", "同构 GAT", 5, ("arm", "M0|GAT")),
    ("T3.2 C组", "T0 无图无特征", 5, ("arm", "M0|MLP")),
    ("T3.2 C组", "T1-z 无图+z", 5, ("arm", "M4|MLP")),
    ("T3.4 D组", "w/o e_writes", 3, ("arm", "M0|3t|no_ewrite")),
    ("T3.4 D组", "w/o e_about", 3, ("arm", "M0|3t|no_eabout")),
    ("T3.4 D组", "w/o e_review", 3, ("arm", "M0|3t|no_ereview")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join("..", "results", "p3_run_index_full.tsv"))
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.index, encoding="utf-8"), delimiter="\t")
            if (r.get("status") or "") == "done"]
    print("已完成 run 总数: %d\n" % len(rows))

    def match(kind, val):
        out = []
        for r in rows:
            if kind == "cols":
                if (r.get("cols") or "") == val and r["dataset"] == "all_2type_paper":
                    out.append(r)
            elif kind == "arm":
                if r["arm"] == val:
                    out.append(r)
            elif kind == "ds_cols":
                ds, feat, cols = val.split("|")
                if r["dataset"] == ds and os.path.basename(r.get("feat") or "") == feat and (r.get("cols") or "") == cols:
                    out.append(r)
        return out

    print("%-10s %-26s %6s %6s %8s" % ("任务", "配置", "期望", "实际", "GPU小时"))
    print("-" * 62)
    total_h = 0.0
    total_n = 0
    seen = set()
    bad = []
    for task, label, want, (kind, val) in EXPECT:
        got = match(kind, val)
        h = sum(float(r.get("wall_s") or 0) for r in got) / 3600.0
        total_h += h
        total_n += len(got)
        for r in got:
            seen.add(r["dir"])
        flag = "" if len(got) == want else "  <<< 不符"
        if flag:
            bad.append((task, label, want, len(got)))
        print("%-10s %-26s %6d %6d %8.1f%s" % (task, label, want, len(got), h, flag))
    print("-" * 62)
    print("以上配置合计 %d 个 run、%.1f GPU 小时" % (total_n, total_h))

    # 未列入上面清单的 run（含 T3.5 超参/编码器/划分、F 组、匹配列 T1-raw 等）
    rest = [r for r in rows if r["dir"] not in seen]
    by_ds = defaultdict(lambda: [0, 0.0])
    for r in rest:
        by_ds[r["dataset"]][0] += 1
        by_ds[r["dataset"]][1] += float(r.get("wall_s") or 0) / 3600.0
    print("\n其余 run（按数据集）：")
    rh = 0.0
    for ds, (n, h) in sorted(by_ds.items(), key=lambda x: -x[1][1]):
        print("  %-24s %4d 个  %7.1f GPU 小时" % (ds, n, h))
        rh += h
    print("  其余合计 %d 个、%.1f GPU 小时" % (len(rest), rh))
    print("\n全部 P3 相关: %d 个 run、%.1f GPU 小时" % (len(rows), total_h + rh))
    print("方案 P3 预算: 116 GPU 小时（14 消融 + 46 C组 + 1 F组 + 34 D组 + 21 超参）")
    if bad:
        print("\n!! 数量不符的配置：")
        for t, lab, w, g in bad:
            print("   %s %s: 期望 %d，实际 %d" % (t, lab, w, g))
    else:
        print("\n所有列入清单的配置数量与方案一致。")

    # 三类图 run 的实测墙钟（方案按 3.8 小时/run 计）
    print("\n三类图 run 的实测墙钟（方案按 3.8 小时/run 计）：")
    tri = [r for r in rows if r["dataset"] == "all_3type_paper"]
    if tri:
        hs = sorted(float(r.get("wall_s") or 0) / 3600.0 for r in tri)
        print("  共 %d 个；中位 %.2f 小时；最小 %.2f；最大 %.2f；合计 %.1f 小时"
              % (len(tri), hs[len(hs) // 2], hs[0], hs[-1], sum(hs)))
        for r in tri:
            print("     %-46s %6.0f 轮  %.2f 小时  AUROC %s"
                  % (r["arm"], float(r.get("epochs") or 0), float(r.get("wall_s") or 0) / 3600.0, r.get("auroc")))


if __name__ == "__main__":
    main()
