# Read-only: check whether runs created during P3 have duplicates (multiple copies with the same dataset+arm+seed) or are missing a seed
import csv
import os
from collections import defaultdict

p = os.path.join("..", "results", "p3_run_index_full.tsv")
rows = [r for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")
        if (r.get("status") or "") == "done"]
P3_START = "2026-09-21T12"
p3 = [r for r in rows if (r.get("created_at") or "") >= P3_START]
print('runs created during P3: %d' % len(p3))

g = defaultdict(list)
for r in p3:
    g[(r["dataset"], r["arm"])].append((int(r["seed"]), r["dir"]))

dup = {k: v for k, v in g.items() if len({s for s, _ in v}) != len(v)}
print("""
=== (dataset, arm) pairs with duplicate seeds ===""")
if not dup:
    print('  None')
for k, v in dup.items():
    seeds = [s for s, _ in v]
    print("  %s %s -> seeds %s" % (k[0], k[1][:40], sorted(seeds)))
    for s, d in sorted(v):
        print("        seed %d  %s" % (s, d))

print("""
=== Seed coverage per arm (during P3) ===""")
for k in sorted(g):
    seeds = sorted(s for s, _ in g[k])
    print("  %-22s %-46s %s" % (k[0], k[1][:46], seeds))
