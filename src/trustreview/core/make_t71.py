# T7.1 full statistics and Holm: collect all comparisons in the study into one master table.
# Two outputs: `T7.1-statistics_summary.md` (for humans / the project team to rewrite) and `t71_stats.json` (machine-readable).
# Protocol:
# * Confirmatory comparisons (9) are the only part that enters the conclusions: final interval + Holm-corrected p + three-way verdict;
# * Exploratory comparisons report effect sizes only and never enter the conclusions (plan §6.2);
# * Verdict wording is unified as "superior / equivalent / inconclusive": interval entirely > +0.01 is superior; entirely within ±0.01 is equivalent; otherwise inconclusive.
# Note: all inner emphasis in this file uses "", not double quotes, because Chinese double quotes get converted to ASCII quotes on write and truncate the Python string.
# Usage (local, working dir /workspace/trustreview):
#   D:\Python\python.exe "Full Experiments\code\make_t71.py"

import json
import os
from datetime import datetime

R = os.path.join("Full Experiments", "results")


def L(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8-sig") as fh:
        return json.load(fh)


def fmt(x, nd=4, sign=False):
    if x is None:
        return "—"
    return ("%+.*f" if sign else "%.*f") % (nd, x)


def ci(c, nd=4):
    return "[%s, %s]" % (fmt(c[0], nd, True), fmt(c[1], nd, True))


out = {"created_at": datetime.now().isoformat(timespec="seconds"),
       "note": 'T7.1 Statistical summary table; 9 confirmatory items uniquely enter conclusions, exploratory only report effect sizes'}

md = []
md.append("""# T7.1 statistics master table (project wrap-up)
""")
md.append('generation time: %s. This table summarizes all P2–P6 comparisons; **only the 9 confirmatory comparisons in §2 enter the conclusions**,'
          """Exploratory comparisons in §3 report only effect sizes and never enter the conclusions.
""" % out["created_at"])

# --- §1 Interpretation criteria ---
md.append("""## 1. Interpretation definitions (unified across the project)
""")
md.append('- **Three-way interpretation**: interval entirely > +0.01 is **superior**; entirely within ±0.01 is **equivalent**; otherwise **uncertain**.'
          'There is no fourth wording, nor is "uncertain" rewritten as "trend".')
md.append('- **Equivalence bound ±0.01**: determined by the noise-floor recheck of P0/T2.4 (measured seed standard deviation did not exceed 1.5× the historical estimate).')
md.append('- **Seed rule**: 10 seeds require ≥8 same direction, 5 seeds require ≥4, 3 seeds require ≥2.')
md.append('- **Interval**: cluster bootstrap 1,000 times by **paper** (or base review); within each replicate, **recompute per seed then average**,'
          'Include seed variance in the interval.')
md.append('- **Multiple comparisons**: Holm applied to p, m=9.')
md.append('- **Lower resolution limit of p**: when all 1,000 bootstraps have the same sign, p is recorded as 0.000; **the table note should say p < 0.001**, not an exact 0.')
md.append('- **AUROC direction**: AUROC in `result.txt` and per-node predictions is always "fake ranked before real" (higher is better);'
          """Offline lexical probes (`t41_summary` etc.) are "true ranked before true"; citing numbers must include direction. **This table has been uniformly annotated**.
""")

# --- §2 Confirmatory comparisons ---
t23 = L("t23_stats_v2.json")
md.append("""## 2. Confirmatory comparisons (9 items, the only part that enters the conclusions)
""")
md.append('| # | A | B | Δ(A−B) | 95% CI (by paper) | p | p(Holm) | seed same direction | interpretation |')
md.append("|---|---|---|---|---|---|---|---|---|")
if t23:
    out["confirmatory"] = []
    for i, c in enumerate(t23["comparisons"], 1):
        md.append("| %d | %s | %s | %s | %s | %.3f | %.3f | %d/%d | **%s** |"
                  % (i, c["a"], c["b"], fmt(c["diff_mean"], 4, True), ci(c["ci95"]),
                     c["p_two_sided"], c["p_holm"], c["n_seed_positive"], c["n_seeds"], c["verdict"]))
        out["confirmatory"].append({"a": c["a"], "b": c["b"], "delta": c["diff_mean"], "ci95": c["ci95"],
                                    "p": c["p_two_sided"], "p_holm": c["p_holm"], "verdict": c["verdict"],
                                    "n_seed": c["n_seeds"], "n_seed_positive": c["n_seed_positive"]})
    md.append("""
**All 9 are "superior"; after Holm correction p is still 0.000 (i.e., p < 0.001).**"""
              """Item 9 (M4 vs cheap fact-checking) was computed additionally in P5; the plan originally said "leave until P5".
""")
    md.append("""Definition reminder: A/B are **paired by the same seed**; Δ is the AUROC difference, direction see §1 (larger is better).
""")
else:
    md.append("""| — | missing t23_stats_v2.json | | | | | | | |
""")

# --- §3 Exploratory comparisons ---
md.append("""## 3. Exploratory comparisons (report effect sizes only, **do not enter conclusions**)
""")

nf = L("t24_noise_floor.json")
md.append("""### 3.1 Noise floor and equivalent bound recheck (P0/T2.4)
""")
if nf:
    md.append('| Metric | Mean | Std (10 seeds) | Historical estimated sd | Ratio | Exceeds 1.5× trigger line |')
    md.append("|---|---|---|---|---|---|")
    for k in ("acc", "auroc"):
        v = nf[k]
        md.append("| %s | %s | %s | %s | %.3f | %s |"
                  % (k.upper(), fmt(v["mean"]), fmt(v["sd_ddof1"]), fmt(v["historical_sd"]),
                     v["ratio_vs_historical"], 'No' if not v["exceeds_trigger"] else '**Yes**'))
    md.append("""
→ Measured seed standard deviation is comparable to the historical estimate (did not exceed the trigger line), **equivalence bound remains ±0.01**.
""")
    out["noise_floor"] = {k: {"mean": nf[k]["mean"], "sd": nf[k]["sd_ddof1"]} for k in ("acc", "auroc")}

md.append("""### 3.2 Group F (learnable reference frame)
""")
md.append('| Comparison | Δ(AUROC) | 95% CI | Same direction across seeds | Note |')
md.append("|---|---|---|---|---|")
md.append('| F − M4 | +0.0105 | [+0.0061, +0.0150] | 5/5 | 5 seeds; interval does not cross 0 but **crosses the +0.01 equivalence bound** → exploratory only |')
md.append("""
Source: item 14 of `t36_rq8.json` (`question` = "learnable reference frame vs. fixed within-paper z (group F)","""
          """Group F auc_a = 0.9457). The same item also appears in `P3-progress_and_acceptance.md` §T3.3.
""")
out["F_group"] = {"delta_vs_M4": 0.0105, "ci95": [0.0061, 0.0150], "n_seed": 5,
                  "source": 't36_rq8.json item 14; see also P3-progress_and_acceptance.md §T3.3'}

rq8 = L("t36_rq8.json")
md.append("""### 3.3 RQ8 (relationship between internal consistency and graph propagation, exploratory)
""")
SHORT = {"M0": "M0", "M1": "M1", "M4": "M4", "M0|MLP": 'M0+MLP (no image)', "M4|MLP": 'M4+MLP (no graph)',
         "M0|GCN": 'Isomorphic GCN', "M0|GAT": 'Isomorphic GAT'}
SHORT["C:feat_all.npz|s_raw,gap_raw,halfsim_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"] = 'Raw 7 columns (no graph)'
SHORT["C:feat_all.npz|s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"] = 'Raw 5 columns + graph (group F)'
SHORT["C:feat_all.npz|s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw|MLP"] = 'Raw 5 columns + MLP (no graph)'
SHORT["C:feat_all.npz|s_raw,gap_raw,halfsim_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw|MLP"] = 'Raw 7 columns + MLP (no graph)'
if rq8:
    VERD = {'Interval falls entirely within the ±0.01 equivalence bounds': 'equivalent',
            'Difference is positive and the interval as a whole exceeds +0.01': 'Superior',
            'Interval crosses the equivalence bound; direction is unclear': 'Uncertain'}
    md.append('| Question | A (AUC) | B (AUC) | Δ(A−B) | 95% CI | Same direction | Interpretation |')
    md.append("|---|---|---|---|---|---|---|")
    for c in rq8["comparisons"]:
        a, b = SHORT.get(c["a"], c["a"][:26]), SHORT.get(c["b"], c["b"][:26])
        md.append('| %s | %s(%.4f) | %s(%.4f) | %s | %s | %s | %s |'
                  % (c.get("question", "—"), a, c["auc_a"], b, c["auc_b"], fmt(c.get("diff"), 4, True),
                     ci(c["ci95"]) if c.get("ci95") else "—", c.get("sign_consistency", "—"),
                     VERD.get(c.get("verdict_vs_equiv"), c.get("verdict_vs_equiv", "—"))))
    md.append("""
Source: `t36_rq8.json` (%d items in total). **RQ8 is exploratory**: report only effect sizes, do not include in conclusions;"""
              """where the "learnable reference frame vs. within-paper fixed z" (group F) entry is also listed in §3.2.
""" % len(rq8["comparisons"]))
    md.append(' > **Notes for reading the table**: the two suffixes in group names must be distinguished — **without `|MLP`** is the one with the graph group'
              "(Group F 'original 5 quantity columns + figures' = directories 215/216/217/223/224, 5 seeds);"
              '**Those with `|MLP`** are the **graph-free** MLP baseline ("raw 5 columns + MLP (no graph)" = directories 218–222).'
              """The two groups' AUCs are 0.9457 and 0.9280 respectively; **they are two different groups, not two readings of the same group**.
""")
    out["rq8"] = rq8["comparisons"]
    out["rq8_arm_key_note"] = ('None | MLP suffix = with graph group (group F 215/216/217/223/224, AUC 0.9457);'
                               'With |MLP suffix = graph-free MLP baseline (218–222, AUC 0.9280). The two keys are distinct from each other,'
                               'The arm column of `p3_run_index_full.tsv` also carries this suffix.')

f5 = L("t36_fig5.json")
md.append("""### 3.4 Hyperparameter sensitivity (material for redrawing paper Figure 5)
""")
if f5:
    b = f5["baseline"]
    md.append("""Main case configuration repeated baseline: n=%d, AUROC **%.4f ± %.4f** (min %.4f / max %.4f).
"""
              % (b["n"], b["mean"], b["sd"], b["min"], b["max"]))
    md.append('| Knob | Value → AUROC | Range |')
    md.append("|---|---|---|")
    for k, cur in f5["curves"].items():
        pts = cur.get("points") or []
        if not pts:
            continue
        s = ';'.join("%s → %.4f" % (p.get("value"), p.get("auroc_mean", p.get("auroc", 0))) for p in pts)
        vals = [p.get("auroc_mean", p.get("auroc", 0)) for p in pts]
        md.append("| %s | %s | %.4f |" % (k, s, (max(vals) - min(vals)) if vals else 0))
    md.append("""
Source: `t36_fig5.json` (%d candidate runs). **Six of the seven knobs are insensitive**,"""
              """Only the range of lr and dropout is close to the noise floor.
""" % f5.get("n_candidate_runs", 0))
    out["hyperparams_baseline"] = b

rd = L("t36_redraw.json")
md.append("""### 3.5 Encoder and training set ratio (setup table material)
""")
if rd:
    blk = rd["setting_table_blocks"]["blocks"]
    md.append('| Setting | n | AUROC mean | Std | Difference from main definition (same 3 seeds) |')
    md.append("|---|---|---|---|---|")
    main3 = blk.get('all_2type_paper (main setting, same 3 seeds)', {}).get("auroc", {}).get("mean")
    for k, v in blk.items():
        a = v["auroc"]
        d = "—" if (main3 is None or k.startswith("all_2type_paper(")) else fmt(a["mean"] - main3, 4, True)
        md.append("| %s | %d | %s | %s | %s |" % (k, v["n"], fmt(a["mean"]), fmt(a["sd"]), d))
    md.append("""
**Blocks with changed partitions are not listed alongside the main table** (r6020/r8010 are changes in partition ratios and belong to the settings table).
""")
    out["setting_blocks"] = blk
    t3 = rd.get("table3_relation_ablation", {})
    if t3:
        md.append("""### 3.6 Paper Table 3 relation ablation (three graph types + no-residual base, redrawing material)
""")
        md.append('| Group | n | Acc | AUROC | Epochs |')
        md.append("|---|---|---|---|---|")
        for k, v in t3["arms"].items():
            md.append("| %s | %d | %s | %s | %s |"
                      % (k, v["n"], fmt(v["acc"]["mean"]), fmt(v["auroc"]["mean"]),
                         fmt(v.get("epochs", {}).get("mean"), 1)))
        md.append("""
Source: `t36_redraw.json`. **The backbone is the three figure types + no residual** (the paper's original configuration),"""
                  """Not the same base as the main protocol (two-type merged graph + residual); the conclusions on the two sides must be written separately.
""")

dn = L("d_nores_stats.json")
md.append("""### 3.7 Group D relation ablation (once for each of the two bases)
""")
if dn:
    md.append('| Backbone | Comparison | Δ(AUROC) | 95% CI |')
    md.append("|---|---|---|---|")
    for c in dn["comparisons"]:
        md.append("| %s | %s | %s | %s |"
                  % (c.get("base") or c.get("dataset", "—"), c.get("label") or c.get("a", "?"),
                     fmt(c.get("delta") or c.get("diff_mean"), 4, True),
                     ci(c["ci95"]) if c.get("ci95") else "—"))
    md.append("""
Source: `d_nores_stats.json` (%d entries). **On both backbones, "removing `e_review` does not decrease but increases"**—"""
              """Contrary to the statements in the paper's original early response materials; this must be corrected when rewriting.
""" % len(dn["comparisons"]))
    out["d_ablation"] = dn["comparisons"]

md.append("\n---\n")
md.append("""## 4. Exploratory effect sizes for P4–P6 (quick reference)
""")
md.append('| Item | Effect size | Source |')
md.append("|---|---|---|")
rows = []
t43 = L("t43_pair.json")
if t43:
    rows.append(('T4.3 Semantic version (+sem_spread − M5)',
                 '%s %s, interpretation %s' % (fmt(t43["delta_mean"], 4, True), ci(t43["delta_ci95_by_paper"]), t43["verdict"]),
                 "t43_pair.json"))
t46 = L("t46_rewrite.json")
if t46:
    r = t46["results"]
    rows.append(('T4.6 Word-level rewriting (rewrite 30% of full text with random replacement)',
                 'halfsim 0.1878→%.4f;spread 0.2701→%.4f' % (r["rand@0.30"]["splice_vs_original|halfsim"],
                                                              r["rand@0.30"]["splice_vs_original|spread"]),
                 "t46_rewrite.json"))
t53 = L("t53_factcheck.json")
if t53:
    v = t53["versions"]
    rows.append(('T5.3 Cheap fact-checking AUROC', "ta %.4f / tab %.4f" % (v["ta"]["test_auroc"], v["tab"]["test_auroc"]),
                 "t53_factcheck.json"))
t54 = L("t54_neardup.json")
if t54:
    d = t54["detectors"]
    rows.append(('T5.4 Near-duplicate retrieval AUROC',
                 "maxcos %.4f / maxjac %.4f / dup8 %.4f" % (d["maxcos"]["test_auroc"],
                                                            d["maxjac"]["test_auroc"], d["dup8"]["test_auroc"]),
                 "t54_neardup.json"))
t63 = L("t63_subset.json")
if t63:
    a, b = t63["variants"]["all_test"], t63["variants"]["excl_small400"]
    rows.append(('T6.3 M4 after excluding small400',
                 '%.4f → %.4f(%s)' % (a["M4"]["auroc_mean"], b["M4"]["auroc_mean"],
                                       fmt(b["M4"]["auroc_mean"] - a["M4"]["auroc_mean"], 4, True)),
                 "t63_subset.json"))
pa = L("p6_analysis.json")
if pa:
    f = pa["T6_1_kfold"]["across_folds"]
    rows.append(('T6.1 Five-fold inter-fold range', "M0 %.4f / M4 %.4f" % (f["M0"]["range"], f["M4"]["range"]),
                 "p6_analysis.json"))
    t62 = pa["T6_2_source"]["datasets"]["p6_t62_source"]
    rows.append(('T6.2 Source grouping M4 vs main definition',
                 '%.4f(%s)' % (t62["M4"]["mean"], fmt(t62["M4"]["mean"] - 0.9346, 4, True)),
                 "p6_analysis.json"))
    t64 = pa["T6_4_row"]["datasets"]["p6_t64_row"]
    rows.append(('T6.4 Row-level Δ(M1−M0)', '%s(%s)' % (fmt(t64["delta_M1_minus_M0"]["delta_mean"], 4, True),
                                                   ci(t64["delta_M1_minus_M0"]["ci95_by_paper"])),
                 "p6_analysis.json"))
ci6 = L("t65_ci.json")
if ci6:
    c = ci6["comparisons"]["v1"]["m4_vs_m0_llm"]
    rows.append(('T6.5 Paired (true LLM rows) M4−M0', '%s %s, %s' % (fmt(c["delta"], 6, True), ci(c["ci95_by_paper"], 6),
                                                              c["verdict"]), "t65_ci.json"))
for a, b, c in rows:
    md.append("| %s | %s | %s |" % (a, b, c))
out["exploratory"] = [{"item": a, "effect": b, "source": c} for a, b, c in rows]

md.append("\n---\n")
md.append("""## 5. Table note template (every table must be able to answer the seven items in plan §6.3)
""")
md.append('| Check item | Unified answer for this project |')
md.append("|---|---|")
md.append('| 1 AUROC direction | Training/prediction side: **false ranked before true** (higher is better); offline lexical probe: true ranked before true |')
md.append('| 2 F1 protocol | The main table lists **Macro-F1** and Micro-F1 in two columns side by side; when citing numbers, the protocol must be stated |')
md.append('| 3 Subtype subset | Use **complementary-class AUC** (computed only between the two sources), which must not be mixed with overall AUC |')
md.append('| 4 Hierarchy and ratio division | Main protocol: **grouped by paper 70/15/15**; row-level version reported separately; five-fold only for robustness |')
md.append("| 5 Whether paper-side information is used | M0/M1/M7 no; M2's `halfsim` no, `gap` uses abstract; M3/M4/M5/M6 yes |")
md.append('| 6 Single run or multiple runs | Main table 10 seeds (mean±std); E/C/D/F groups 3–5 seeds; single runs go to appendix |')
md.append('| 7 Whether it matches the archive | All metrics recomputed post hoc from `test_predictions.npz`; Table 1 uses 13,747 (not 12,951) |')

with open(os.path.join(R, 'T7.1-Statistical summary table.md'), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md) + "\n")
with open(os.path.join(R, "t71_stats.json"), "w", encoding="utf-8", newline="\n") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
    fh.write("\n")
print('Write out T7.1-statistics_summary.md and t71_stats.json')
print('confirmatory %d items; exploratory quick reference %d items' % (len(out.get("confirmatory", [])), len(rows)))
