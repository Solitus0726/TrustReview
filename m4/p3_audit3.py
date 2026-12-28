# 只读：查 P3 期间创建的 run 有无重复（同 dataset+arm+seed 多份）或缺 seed
import csv
import os
from collections import defaultdict

p = os.path.join("..", "results", "p3_run_index_full.tsv")
rows = [r for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")
        if (r.get("status") or "") == "done"]
P3_START = "2026-09-21T12"
p3 = [r for r in rows if (r.get("created_at") or "") >= P3_START]
print("P3 期间创建的 run: %d" % len(p3))

g = defaultdict(list)
for r in p3:
    g[(r["dataset"], r["arm"])].append((int(r["seed"]), r["dir"]))

dup = {k: v for k, v in g.items() if len({s for s, _ in v}) != len(v)}
print("\n=== 有重复 seed 的 (数据集, 臂) ===")
if not dup:
    print("  无")
for k, v in dup.items():
    seeds = [s for s, _ in v]
    print("  %s %s -> seeds %s" % (k[0], k[1][:40], sorted(seeds)))
    for s, d in sorted(v):
        print("        seed %d  %s" % (s, d))

print("\n=== 各臂的 seed 覆盖（P3 期间） ===")
for k in sorted(g):
    seeds = sorted(s for s, _ in g[k])
    print("  %-22s %-46s %s" % (k[0], k[1][:46], seeds))
