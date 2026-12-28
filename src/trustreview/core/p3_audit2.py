# Read-only: check WallSeconds missingness and the actual epoch counts of the three graph-type runs (to explain why they are so much faster than budget)
import csv
import os

p = os.path.join("..", "results", "p3_run_index_full.tsv")
rows = [r for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t")
        if (r.get("status") or "") == "done"]
print('Completed runs: %d' % len(rows))

missing = [r for r in rows if not r.get("wall_s") or r["wall_s"] in ("None", "")]
print('WallSeconds missing: %d' % len(missing))
for r in missing[:20]:
    print("   %-52s arm=%-34s epochs=%s" % (r["dir"], r["arm"][:34], r.get("epochs")))

print()
print('=== Actual epochs and wall clock of the three figure run types (plan estimated at 3.8 hours/run, about 550 epochs) ===')
tri = [r for r in rows if r["dataset"] == "all_3type_paper"]
tot = 0.0
for r in sorted(tri, key=lambda x: x["arm"]):
    try:
        ws = float(r["wall_s"]) / 3600.0
    except (TypeError, ValueError):
        ws = None
    ep = r.get("epochs")
    tot += ws or 0
    print('   %-24s seed=%-2s %6s rounds  %s  AUROC %s' % (
        r["arm"], r["seed"], ep, ('%.2f hours' % ws) if ws else 'Wall clock missing', r.get("auroc")))
print('   total %.1f GPU hours (plan expected 72 hours = 19 runs x 3.8h)' % tot)

print()
print('=== Epoch distribution per dataset/arm (to check whether early stopping is normal) ===')
from collections import defaultdict
by = defaultdict(list)
for r in rows:
    try:
        by[r["dataset"]].append(int(r["epochs"]))
    except (TypeError, ValueError):
        pass
for ds, eps in sorted(by.items()):
    eps = sorted(eps)
    print('   %-24s n=%-4d rounds median %-5d min %-5d max %-5d' %
          (ds, len(eps), eps[len(eps) // 2], eps[0], eps[-1]))
