# P7 item-by-item acceptance self-check: turn the acceptance criteria of the four P7 tasks in the experiment plan into executable checks, output PASS/FAIL for each.
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\verify_p7.py"

import csv
import json
import os
import re
import sys

R = os.path.join("Full Experiments", "results")
res = []


def chk(task, item, ok, detail=""):
    res.append((task, item, bool(ok), detail))


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh) if name.endswith(".json") else open(p, encoding="utf-8").read()


# --- T7.1
t71 = load('T7.1-Statistical summary table.md') or ""
t71j = load("t71_stats.json") or {}
t23 = load("t23_stats_v2.json") or {}
comp = t23.get("comparisons", [])
chk("T7.1", '9 confirmatory comparisons complete', len(comp) == 9, "n=%d" % len(comp))
chk("T7.1", '9 interpretations are all one of three values',
    all(c.get("verdict") in ('Superior', 'equivalent', 'Uncertain') for c in comp),
    str(sorted({c.get("verdict") for c in comp})))
chk("T7.1", 'Multiple comparisons use Holm (has p_holm field)', all("p_holm" in c for c in comp))
bad = [w for w in ['Interval falls entirely within', 'Difference is positive and interval', 'Direction unclear'] if w in t71]
chk("T7.1", 'The reading terminology has been unified (no old wording remains)', not bad, str(bad))
chk("T7.1", 'Summary table contains three-valued wording', all(w in t71 for w in ['Superior', 'equivalent', 'Uncertain']))
chk("T7.1", 'Uncertain items not included in the conclusion paragraph',
    'Uncertain' not in t71.split("## 2")[1].split("## 3")[0] if "## 2" in t71 else False,
    'Section 2 (confirmatory) contains no "uncertain"')

# --- T7.2
t72 = load('T7.2-Table and figure finalization and definition review.md') or ""
t72j = load("t72_tables.json") or {}
tbl1 = t72j.get("table1", {})
chk("T7.2", 'Table 1 corrected to 13,747', tbl1.get("all", {}).get("total") == 13747,
    "total=%s" % tbl1.get("all", {}).get("total"))
chk("T7.2", "Table 1's AI-led true reviews are 796", tbl1.get("ai_led", {}).get("real") == 796)
sec1 = t72.split('## 1. Review of seven definitions')[1].split("## 2.")[0] if '## 1. Review of seven definitions' in t72 else ""
rows7 = [ln for ln in sec1.splitlines() if ln.startswith("| ") and "---" not in ln]
# Of the 16 finalized items, T11 (fusion table) was cancelled and has no metric to verify, so the verification table should have 15 rows.
chk("T7.2", 'Seven-item review table covers all in-use tables and figures (15 rows)', len(rows7) - 1 == 15,
    'row count=%d (T11 fusion table has been cancelled, not included)' % (len(rows7) - 1))
chk("T7.2", 'Each row answers seven items (number of columns = 8)',
    all(ln.count("|") >= 9 for ln in rows7[1:]), 'Includes header and separator row')
chk("T7.2", '5 qualitative cases complete', len(t72j.get("cases", [])) == 5,
    "n=%d" % len(t72j.get("cases", [])))
sec9 = t72.split("""## 9. Qualitative cases
""")[1].split("## 10.")[0] if """## 9. Qualitative cases
""" in t72 else ""
chk("T7.2", 'Each case is labeled with "where it doesn\'t match" and "location"',
    sec9.count("- **Where it doesn't match**:") == 5 and sec9.count('- **Location**:') == 5,
    'mismatch=%d position=%d' % (sec9.count("- **Where it doesn't match**:"), sec9.count('- **Location**:')))
chk("T7.2", 'Includes 1 model missed-detection case (reported truthfully)', 'Model missed detection' in sec9)
cs = load("t72_case_score.json")
chk("T7.2", 'Case interpretation settled (both hit rate and agreement rate have numbers)',
    bool(cs) and "hit_rate" in cs and "agreement_with_model_detection" in cs,
    ("" if not cs else 'Hit %d/%d=%.2f; agreement %d/%d=%.2f'
     % (cs["n_human_correct"], cs["n_cases"], cs["hit_rate"],
        cs["n_agree_with_model"], cs["n_cases"], cs["agreement_with_model_detection"])))
chk("T7.2", 'Report the two numbers separately and state the sample-size limitation (do not write it as 100% accurate)',
    'Must not be written as "100% accurate"' in t72 and "Wilson" in t72 and 'Correct localization does not equal correct detection' in t72)
chk("T7.2", 'The reading rationale has been archived', os.path.exists(os.path.join(R, "t72_case_verdicts.tsv")))
chk("T7.2", 'fusion table marked as cancelled', 'Cancel' in t72 and 'fusion table' in t72)
plan = open('experiment_plan.md', encoding="utf-8").read()
chk("T7.2", 'Plan §10 deliverables list also marks the fusion table as cancelled', 'fusion table has been cancelled' in plan)
figs = [f for f in os.listdir(os.path.join(R, "figs")) if f.startswith("t72_")]
chk("T7.2", 'All four new figures are present', len(figs) == 4, str(sorted(figs)))
chk("T7.2", 'blind rating form exists', os.path.exists(os.path.join(R, 'T7.2-Case interpretation table.html')))
sc = t72j.get("rq8") or []
chk("T7.2", 'Shortcut audit has been committed', os.path.exists(os.path.join(R, "t72_shortcut_audit.json")))

# --- T7.3
t73 = load('T7.3-Assertion check and sign revision list.md') or ""
t73j = load("t73_assertions.json") or {}
A = t73j.get("assertions", [])
chk("T7.3", 'Assertion checklist entries complete (≥11)', len(A) >= 11, "n=%d" % len(A))
for name, pat in [('A1 summary outperforming LLMs', "outperforming"),
                  ("A2 contribution point 2's reviewer", "structural interactions among reviewers"),
                  ("A3 contribution point 3's first dataset", "first dataset"),
                  ('A4 training set ratio 7:2:1', "7:2:1"),
                  ('A5 Figure 5 conclusion sentence', "learn spurious"),
                  ("A6 Table 2's TrustReview row", "80.39  80.39  87.38")]:
    hit = any(pat in a["text"] for a in A) or pat in t73
    chk("T7.3", 'Must-change items are in the table:' + name, hit)
chk("T7.3", 'Table 2 row changed to mean±std has been written into the disposition recommendation',
    any('Mean±SD' in a["suggest"] for a in A))
S = t73j.get("symbols", [])
chk("T7.3", 'Notation revision list ≥9 items (the eight in v2 + new findings)', len(S) >= 9, "n=%d" % len(S))
chk("T7.3", 'Each entry has an implementation status',
    all(s[5] in ('Finalized (numbers verified)', 'Hand over to the project team', 'Cannot be verified (source suspected to be in early reply materials)', 'Needs to be synced')
        or 'Final version' in s[5] for s in S),
    str(sorted({s[5] for s in S})))
chk("T7.3", 'R4-3 / R4-7 corresponding entries are verifiable', "R4-3" in t73 and "R4-7" in t73)
ds = t73j.get("dataset_compare") or {}
chk("T7.3", 'Dataset comparison table materials complete (≥10 items)', len((ds.get("rows") or [])) >= 10,
    "n=%d" % len(ds.get("rows") or []))
chk("T7.3", 'Determined that the first dataset does not hold and provided a fix',
    'No longer holds' in (ds.get("impact") or "") and 'First' in (ds.get("impact") or ""))
chk("T7.3", 'Items that cannot be found are marked as unconfirmed rather than fabricated',
    'Unconfirmed' in (ds.get("impact") or ""))

# --- T7.4
rp = os.path.join(R, 'T7.4-run summary table.tsv')
rows = list(csv.DictReader(open(rp, encoding="utf-8"), delimiter="\t")) if os.path.exists(rp) else []
chk("T7.4", 'run summary table exists and has ≥342 rows', len(rows) >= 342, "n=%d" % len(rows))
for col, name in [("arm_label", 'tag/group'), ("seed", "seed"), ("acc", 'Metric'),
                  ("status", 'status'), ("epochs", 'real epoch'), ("wall_s", 'Wall clock')]:
    miss = [r for r in rows if r.get(col, "") in ("", "None") and r.get("status") == "done"]
    chk("T7.4", 'all done runs have ' + name, not miss, 'Missing %d' % len(miss))
chk("T7.4", 'the incomplete run has been replaced by a rerun with the same group and same seed',
    all(any(r2["arm_label"] == r["arm_label"] and r2["seed"] == r["seed"]
            and r2["status"] == "done" for r2 in rows)
        for r in rows if r["status"] != "done"))
man = os.path.join(R, "server_archive_manifest.tsv")
if os.path.exists(man):
    mr = list(csv.DictReader(open(man, encoding="utf-8"), delimiter="\t"))
    nfile = sum(1 for r in mr if r.get("verified") == "ok")
    chk("T7.4", 'Content digest list: all real files verified consistent',
        nfile > 2000 and all(r.get("verified") in ("ok", "-", None) for r in mr),
        '%d files consistent' % nfile)
ar = t72j.get("figs") if t72j else None
t74 = load('T7.4-Archiving and run summary table.md') or ""
chk("T7.4", 'The product index covers the case figures and all table figures (including 4 t72 figures)',
    all(f.split(os.sep)[-1] in t74 for f in (ar or {}).values()) if ar else False)
chk("T7.4", 'No missing items in the product index', '**Missing**' not in t74)

# --- output
print("%-6s %-46s %-5s %s" % ('Task', 'Acceptance item', 'Result', 'Note'))
print("-" * 100)
nfail = 0
for task, item, ok, detail in res:
    if not ok:
        nfail += 1
    print("%-6s %-46s %-5s %s" % (task, item, "PASS" if ok else "FAIL", detail))
print("-" * 100)
print('%d items in total, PASS %d, FAIL %d' % (len(res), len(res) - nfail, nfail))
sys.exit(1 if nfail else 0)
