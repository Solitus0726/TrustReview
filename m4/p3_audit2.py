# 只读：查 WallSeconds 缺失情况 + 三类图 run 的真实轮数（解释为什么比预算快这么多）
import csv
import os

p = os.path.join("..", "results", "p3_run_index_full.tsv")
rows = [r for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")
        if (r.get("status") or "") == "done"]
print("已完成 run: %d" % len(rows))

missing = [r for r in rows if not r.get("wall_s") or r["wall_s"] in ("None", "")]
print("WallSeconds 缺失: %d 个" % len(missing))
for r in missing[:20]:
    print("   %-52s arm=%-34s epochs=%s" % (r["dir"], r["arm"][:34], r.get("epochs")))

print()
print("=== 三类图 run 的真实轮数与墙钟（方案按 3.8 小时/run、约 550 轮估） ===")
tri = [r for r in rows if r["dataset"] == "all_3type_paper"]
tot = 0.0
for r in sorted(tri, key=lambda x: x["arm"]):
    try:
        ws = float(r["wall_s"]) / 3600.0
    except (TypeError, ValueError):
        ws = None
    ep = r.get("epochs")
    tot += ws or 0
    print("   %-24s seed=%-2s %6s 轮  %s  AUROC %s" % (
        r["arm"], r["seed"], ep, ("%.2f 小时" % ws) if ws else "墙钟缺失", r.get("auroc")))
print("   合计 %.1f GPU 小时（方案预期 72 小时 = 19 run x 3.8h）" % tot)

print()
print("=== 各数据集/臂的轮数分布（看早停是否正常） ===")
from collections import defaultdict
by = defaultdict(list)
for r in rows:
    try:
        by[r["dataset"]].append(int(r["epochs"]))
    except (TypeError, ValueError):
        pass
for ds, eps in sorted(by.items()):
    eps = sorted(eps)
    print("   %-24s n=%-4d 轮数 中位 %-5d 最小 %-5d 最大 %-5d" %
          (ds, len(eps), eps[len(eps) // 2], eps[0], eps[-1]))
