# Verify that all numbers in "experiment_results.md" match the stored artifacts (including the new Table 1 and Figure 5 sections).
import io
import json
import os

R = "Full Experiments/results"
t = io.open('initial_submission/full_revision_experiments/experiment_results.md', encoding="utf-8").read()
bad = 0


def L(n):
    with io.open(os.path.join(R, n), encoding="utf-8") as fh:
        return json.load(fh)


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-44s %s %s" % (name, "OK  " if ok else "FAIL", detail))


st = L("t23_stats_v2.json")["comparisons"]
for c in st:
    chk('Confirmatory comparison %s-%s' % (c["a"], c["b"]),
        ("%+.4f" % c["diff_mean"]) in t and ("%+.4f" % c["ci95"][0]) in t
        and ("%+.4f" % c["ci95"][1]) in t,
        "%+.4f [%+.4f, %+.4f]" % (c["diff_mean"], c["ci95"][0], c["ci95"][1]))

f5 = L("t36_fig5.json")
# The reference line in Figure 5 now uses main-table M4 (10 seeds, same source as paper Table 2), no longer the n=13 mixed value from t36_fig5
_m4a = L("t21_main_table.json")["summary"]["M4"]["argmax_auroc"]
chk('Figure 5 reference line = main table M4 %.4f±%.4f' % (_m4a["mean"], _m4a["sd"]),
    "%.4f" % _m4a["mean"] in t and "%.4f" % _m4a["sd"] in t,
    'Product %.4f±%.4f; 0.9326 should no longer appear in the document as a reference line: %s'
    % (_m4a["mean"], _m4a["sd"], 'No' if 'relative to default tier 0.9326' not in t else 'Yes'))
for knob, vals in f5["curves"].items():
    ok = all(("%.4f" % v["mean"]) in t for v in vals.values())
    chk("Figure 5 %s" % knob, ok,
        " | ".join("%s %.4f±%.4f" % (k, v["mean"], v["sd"]) for k, v in vals.items()))

sb = L("t36_redraw.json")["setting_table_blocks"]["blocks"]
chk('Encoder block minilm/bgebase/bgelarge',
    all(("%.4f" % sb[k]["auroc"]["mean"]) in t for k in ["enc_minilm", "enc_bgebase", "enc_bgelarge"]),
    " / ".join("%.4f" % sb[k]["auroc"]["mean"] for k in ["enc_minilm", "enc_bgebase", "enc_bgelarge"]))
chk('Three levels of train set ratio',
    all(("%.4f" % sb[k]["auroc"]["mean"]) in t
        for k in ["all_2type_paper_r6020", "all_2type_paper_r8010", 'all_2type_paper (main setting, same 3 seeds)']),
    " / ".join("%.4f" % sb[k]["auroc"]["mean"]
               for k in ['all_2type_paper (main setting, same 3 seeds)', "all_2type_paper_r6020",
                         "all_2type_paper_r8010"]))

# Table 1 numbers (read directly from the CSV)
import pandas as pd
df = pd.read_csv("Full Experiments/code/data/rebu_reviews/dataset0416_rebuttal.csv")
ct = pd.crosstab(df["source"], df["label"])
t1_ok = all(str(x) in t for x in ["6,359", "3,650", "10,009", "796", "2,942", "3,738",
                                 "7,155", "6,592", "13,747", "2,896"])
chk('Table 1 all nine numbers and paper counts', t1_ok and int(ct.loc["LLM", 0]) == 796
    and int(ct.loc["LLM", 1]) == 2942 and int(ct.loc["concatenate", 1]) == 3650,
    'LLM real %d fake %d / concatenated fake %d' % (ct.loc["LLM", 0], ct.loc["LLM", 1], ct.loc["concatenate", 1]))
chk('Split sizes 2,027/434/435 papers and 9,629/2,051/2,067 rows',
    all(x in t for x in ["2,027", "434", "435", "9,629", "2,051", "2,067"]))

# Newly run ablation (T7.6): block one text representation is done, block three attention is still running
import os as _os
_t76 = _os.path.join(R, "t76_result.json")
if _os.path.exists(_t76):
    d76 = json.load(io.open(_t76, encoding="utf-8"))
    b = d76["blocks"].get("t76_notext")
    if b:
        chk('T7.6 Block 1 text ablation paired difference −0.2996 [−0.3138, −0.2851]',
            "−0.2996" in t and "−0.3138" in t and "−0.2851" in t,
            "%+.4f [%+.4f, %+.4f] %s" % (b["delta_mean"], b["ci95_by_paper"][0],
                                         b["ci95_by_paper"][1], b["verdict_vs_equiv"]))
        chk('T7.6 Block 1 collapse numbers 0.5201 / 0.5000 / 0.3421',
            all(x in t for x in ["0.5201", "0.5000", "0.3421"]))
    attn = d76["blocks"].get("t76_attn")
    chk('T7.6 Block 3 attention aggregation Δ+0.0023 [−0.0039, +0.0081] equivalent',
        attn is not None and all(x in t for x in ["+0.0023", "−0.0039", "+0.0081"]),
        ("%+.4f [%+.4f, %+.4f] %s" % (attn["delta_mean"], attn["ci95_by_paper"][0],
                                      attn["ci95_by_paper"][1], attn["verdict_vs_equiv"])
         if attn else 'Block 3 missing'))
    chk('T7.6 Block 3 per-seed variant AUROC 0.8000 / 0.8038 / 0.8025',
        all(x in t for x in ["0.8000", "0.8038", "0.8025"]))
    chk('T7.6 Table 3 all three blocks complete (7.1/7.2/7.3)',
        all(x in t for x in ["""### 7.1 Text representation
""", """### 7.2 Relation by relation
""", """### 7.3 Attention aggregation
"""]))
    chk('No longer has the "running" placeholder', 'Batch running' not in t)

    # 7.1 The three baseline columns (Acc/AUROC/Macro-F1) are not in t76_result.json (that file stores only AUROC),
    # Source is the same batch of baseline runs in the run summary table (directories 2/5/6, three graph types + residual + no feature injection).
    _tsv = os.path.join(R, 'T7.4-run summary table.tsv')
    if os.path.exists(_tsv):
        _rows = [l.rstrip("\r\n").split("\t") for l in io.open(_tsv, encoding="utf-8")]
        _h = {k: n for n, k in enumerate(_rows[0])}
        _base = {r[_h["run"]]: r for r in _rows[1:]
                 if r[_h["dataset"]] == "all_3type_paper" and r[_h["arm_label"]] == "M0|3t"
                 and r[_h["residual"]] == "True"}
        _want = {"2": ("0.7325", "0.7935", "0.7054"), "5": ("0.7339", "0.8056", "0.7193"),
                 "6": ("0.7325", "0.8005", "0.7217")}
        _ok = all(k in _base and _base[k][_h["acc"]][:6] == v[0]
                  and _base[k][_h["auroc"]][:6] == v[1]
                  and _base[k][_h["macro_f1"]][:6] == v[2] for k, v in _want.items())
        chk('T7.6 Block 1 baseline three columns (run summary table 2/5/6)', _ok and all(
            x in t for v in _want.values() for x in v),
            " / ".join("%s AUROC %s" % (k, _base[k][_h["auroc"]][:6])
                       for k in sorted(_want) if k in _base))

# Navigation block linking the paper tables/figures to this document (the project team asked which table is authoritative, so it is made into a checkable assertion)
_m4 = L("t21_main_table.json")["summary"]["M4"]
chk("navigation block: which section each of the paper's Table 1/Table 2/Table 3/Figure 5 corresponds to",
    all(x in t for x in ['Table 1** → Section 1', "Table 2's TrustReview row** → Section 2's M4 row",
                         'Table 3** → Section 7', 'Figure 5** → Section 6'])
    and """## II. Main table (corresponds to paper Table 2
""" in t,
    'Table 2 row: Macro-F1 %.4f / Acc %.4f / AUROC %.4f'
    % (_m4["argmax_macro_f1"]["mean"], _m4["argmax_acc"]["mean"], _m4["argmax_auroc"]["mean"]))
chk('navigation block: two anti-confusion reminders (Section 7 ↔ Section 2 not comparable, only the first row of Section 5 is the main table)',
    all(x in t for x in ['Do not mix the two usages', 'Section 7 runs on three types of graphs', 'Section 5 has only the first row as the main table']))

# Table structure (escaped pipes \| do not count as column separators)
LINES = t.split("\n")
i = 0
tb = badtb = 0
while i < len(LINES):
    if LINES[i].startswith("|"):
        b = []
        j = i
        while j < len(LINES) and LINES[j].startswith("|"):
            b.append(LINES[j])
            j += 1
        tb += 1
        c = {}
        for x in b:
            n = x.replace("\\|", "").count("|")   # Strip escaped vertical bars
            c[n] = c.get(n, 0) + 1
        if len(c) > 1:
            badtb += 1
            print('   !! table %d has inconsistent column counts: %s' % (tb, c))
        i = j
    else:
        i += 1
chk('Table column counts match (total %d tables)' % tb, badtb == 0, 'Inconsistent %d images' % badtb)

print("""
FAIL total %d items; row count %d""" % (bad, len(LINES)))
