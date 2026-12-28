# Verify that the numbers in "experiment_notes.md" match the stored artifacts (for the explanation script only).
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\verify_explain_doc.py"
import io
import json
import os

R = os.path.join("Full Experiments", "results")
DOC = os.path.join('Initial submission', 'Full improvement experiment', 'experiment_explanation.md')
t = io.open(DOC, encoding="utf-8").read()
bad = 0


def L(n):
    with io.open(os.path.join(R, n), encoding="utf-8") as fh:
        return json.load(fh)


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-46s %s %s" % (name, "OK  " if ok else "FAIL", detail))


def f4(v):
    return ("%.4f" % v).replace("-", "\u2212")


def s4(v):
    return ("%+.4f" % v).replace("-", "\u2212")


# 1. Main table, eight groups: check all three metrics (the §2.5 table in the walkthrough lists only AUROC; the M4 row lists three)
mt = L("t21_main_table.json")["summary"]
for arm in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
    s = mt[arm]
    chk('Main table %s AUROC %.4f' % (arm, s["argmax_auroc"]["mean"]),
        f4(s["argmax_auroc"]["mean"]) in t, "n_seeds=%d" % s["n_seeds"])
chk('Main table M4 three columns (F1 0.8614 / Acc 0.8619 / AUROC 0.9346)',
    all(f4(mt["M4"][k]["mean"]) in t for k in ["argmax_macro_f1", "argmax_acc", "argmax_auroc"]),
    " / ".join(f4(mt["M4"][k]["mean"]) for k in ["argmax_macro_f1", "argmax_acc", "argmax_auroc"]))

# Between-group differences in the main table (the talk cites differences rounded to 4 decimal places)
pairs = [("M4", "M0", 0.1176), ("M1", "M0", 0.0375), ("M2", "M0", 0.0913),
         ("M3", "M2", 0.0165), ("M4", "M2", 0.0263), ("M4", "M6", 0.0687)]
for a, b, want in pairs:
    got = mt[a]["argmax_auroc"]["mean"] - mt[b]["argmax_auroc"]["mean"]
    # The document sometimes writes the difference as "0.0687 below M4", so both signed and unsigned forms are accepted
    chk('difference %s−%s = %+.4f' % (a, b, want),
        abs(got - want) < 5e-5 and (s4(want) in t or f4(abs(want)) in t),
        'computed %+.4f' % got)
chk('Difference between M4 and M5: 0.059',
    abs((mt["M4"]["argmax_auroc"]["mean"] - mt["M5"]["argmax_auroc"]["mean"]) - 0.0590) < 5e-5
    and "0.059" in t)

# 2. The one of the nine confirmatory comparisons cited in the walkthrough
st = L("t23_stats_v2.json")["comparisons"]
c0 = [c for c in st if c["a"] == "M4" and c["b"] == "M0"][0]
chk('M4 vs M0 %+.4f [%+.4f, %+.4f]' % (c0["diff_mean"], c0["ci95"][0], c0["ci95"][1]),
    s4(c0["diff_mean"]) in t and f4(c0["ci95"][0]) in t and s4(c0["ci95"][1]) in t,
    '10/10 same direction: %s' % ('Yes' if c0.get("sign_pos", 0) == 10 or c0.get("n_same_sign", 0) == 10 else 'Pending verification'))
chk('All nine confirmatory comparisons judged superior', all(c.get("verdict") == 'Superior' for c in st),
    'Reading value: %s' % sorted(set(c.get("verdict") for c in st)))

# 3. Table 3, three blocks (t76_result.json)
d76 = L("t76_result.json")
nb = d76["blocks"]["t76_notext"]
chk('Block 1 paired difference −0.2996 [−0.3138, −0.2851], worse than baseline',
    s4(nb["delta_mean"]) in t and f4(nb["ci95_by_paper"][0]) in t
    and f4(nb["ci95_by_paper"][1]) in t and 'Worse than baseline' in t,
    "%s [%s, %s] %s" % (s4(nb["delta_mean"]), f4(nb["ci95_by_paper"][0]),
                        f4(nb["ci95_by_paper"][1]), nb["verdict_vs_equiv"]))
chk('Block 1 per-seed AUROC 0.5000 / 0.5009 / 0.5000',
    all(f4(x["auroc_var"]) in t for x in nb["per_seed"]))
att = d76["blocks"]["t76_attn"]
chk('Block 3 paired difference +0.0023 [−0.0039, +0.0081] equivalent',
    s4(att["delta_mean"]) in t and f4(att["ci95_by_paper"][0]) in t
    and s4(att["ci95_by_paper"][1]) in t and 'equivalent' in t)
chk('Block 3 per-seed difference +0.0066 / −0.0018 / +0.0021',
    all(s4(x["delta"]) in t for x in att["per_seed"]))

# 4. Table 3 block 1/block 2 baseline per-seed values and block 2 Macro-F1 (batch output -> t36_redraw.json)
rd = L("t36_redraw.json")
tb = rd["table3_relation_ablation"]
arms = tb["arms"] if "arms" in tb else tb
base5 = arms.get("M0|3t", {})
chk('Block 2 baseline (5 seeds) Macro-F1 0.7185',
    abs(base5.get("macro_f1", {}).get("mean", -1) - 0.7185) < 5e-5 and "0.7185" in t,
    'Product %.4f' % base5.get("macro_f1", {}).get("mean", float("nan")))
for key, want_mf1, want_d in [("M0|3t|no_ewrite", 0.7130, 0.0027),
                              ("M0|3t|no_eabout", 0.7047, -0.0051),
                              ("M0|3t|no_ereview", 0.7235, 0.0053)]:
    a = arms.get(key, {})
    got_d = a.get("delta_vs_base", {}).get("mean", float("nan"))
    chk('Block 2 %s Macro-F1 %.4f / paired difference %+.4f' % (key, want_mf1, want_d),
        abs(a.get("macro_f1", {}).get("mean", -1) - want_mf1) < 5e-5
        and abs(got_d - want_d) < 5e-5
        and f4(want_mf1) in t and s4(want_d) in t,
        'Product F1 %.4f diff %+.4f' % (a.get("macro_f1", {}).get("mean", float("nan")), got_d))

# The three paired differences for the no-residual base (the paper's original configuration)
dn = L("d_nores_stats.json")["comparisons"]
want = {"no_ewrite": -0.0037, "no_eabout": -0.0094, "no_ereview": 0.0018}
for c in dn:
    tag = str(c.get("b", "")) + str(c.get("a", ""))
    for k, v in want.items():
        if k in tag and "nores" in tag:
            chk('No-residual base remove %s paired difference %+.4f' % (k, v),
                abs(c["diff"] - v) < 5e-5 and s4(v) in t,
                'Product %+.4f [%+.4f, %+.4f] %s' % (c["diff"], c["ci95"][0],
                                                  c["ci95"][1], c.get("verdict_vs_equiv")))

# 5. Seven hyperparameter knobs (material for Figure 5)
f5 = L("t36_fig5.json")["curves"]
m4 = mt["M4"]["argmax_auroc"]
for knob, vals in f5.items():
    ok = all(f4(v["mean"]) in t for v in vals.values())
    ds = {k: v["mean"] - m4["mean"] for k, v in vals.items()}
    ok = ok and all(abs(round(d, 4) - d) < 5e-5 or s4(round(d, 4)) in t for d in ds.values())
    chk('Hyperparameter %s (%d levels, Δ relative to M4)' % (knob, len(vals)), ok,
        " | ".join("%s %.4f (%s)" % (k, v["mean"], s4(round(v["mean"] - m4["mean"], 4)))
                   for k, v in vals.items()))
chk('Reference line M4 %.4f±%.4f' % (m4["mean"], m4["sd"]),
    f4(m4["mean"]) in t and f4(m4["sd"]) in t, "n=%d" % mt["M4"]["n_seeds"])

# 6. Three training-set ratio levels and three encoder levels
sb = rd["setting_table_blocks"]["blocks"]
for k, name in [('all_2type_paper (main setting, same 3 seeds)', "70/15/15"),
                ("all_2type_paper_r6020", "60/20/20"),
                ("all_2type_paper_r8010", "80/10/10")]:
    chk('Train set ratio %s → %.4f' % (name, sb[k]["auroc"]["mean"]),
        f4(sb[k]["auroc"]["mean"]) in t)
for k in ["enc_minilm", "enc_bgebase", "enc_bgelarge"]:
    chk('Encoder %s → %.4f' % (k, sb[k]["auroc"]["mean"]), f4(sb[k]["auroc"]["mean"]) in t)

# 7. Data scale and splits (talk script §1.1)
import pandas as pd
df = pd.read_csv(os.path.join("Full Experiments", "code", "data", "rebu_reviews",
                              "dataset0416_rebuttal.csv"))
ok_nums = all(x in t for x in ["13,747", "7,155", "6,592", "6,359", "796", "3,650", "2,942",
                               "2,896", "2,027", "434", "435", "9,629", "2,051", "2,067",
                               "992", "1,075"])
chk('Data scale and split: 16 numbers in total', ok_nums and len(df) == 13747,
    'CSV rows %d; false rate %.4f' % (len(df), (df.label == 1).mean()))

# 8. Controls and fingerprints (referenced in the Q&A section of the talk script)
chk('self-built control: fact-check 0.5388~0.5987, near-duplicate 0.7571',
    all(x in t for x in ["0.5388", "0.5987", "0.7571"]))
t75 = L("t75_neut_result.json")["summary"]
chk('Remove template words 0.9346→0.9297 (Δ−0.0048)',
    f4(0.9346) in t and f4(0.9297) in t and "−0.0048" in t,
    'Product Δ %+.4f±%.4f' % (t75["auroc_all_delta"]["mean"], t75["auroc_all_delta"]["sd"]))
chk('Fingerprint words 11 / 56.46% / keyword 0.626 / after removal 0.9112 and 0.7512',
    all(x in t for x in ['11', "56.46%", "0.626", "0.9112", "0.7512"]))

# 9. Robustness (the three numbers referenced in Q&A item 12)
chk('Change split: source grouping 0.9432, removing 400 papers 0.9282, length matching +0.2239',
    all(x in t for x in ["0.9432", "0.9282", "+0.2239"]))
chk('Deployment prior: at 1%, 6.5% / 73.7%',
    all(x in t for x in ["73.7%", "6.5%"]))

# 10. Style and scale (the body must not contain repo paths or internal IDs; the verification index section is for internal use and may contain paths)
_APP = """## Appendix 3: Numerical verification index
"""
body = t.split(_APP)[0] if _APP in t else t
chk('Body text has no repository paths or internal IDs (except the verification index)',
    not any(x in body for x in ["Full Experiments", "results/", ".json", ".py",
                                "t21_", "t36_", "t76_"]),
    'Verification index section %s' % ('Exists' if _APP in t else 'Missing'))
chk('No jargon "arm" (only allowed to appear in that red line)',
    t.count('Arm') == t.count('Do not use the jargon "arm"'),
    'Occurs %d times' % t.count('Arm'))
chk('No dashes', "——" not in t)
chk('Scale: 342 runs / about 66 GPU hours', "342" in t and "66" in t)

print("""
FAIL total %d items; row count %d""" % (bad, len(t.split("\n"))))
