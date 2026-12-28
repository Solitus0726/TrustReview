# Verify "revision_experiment_report-methods-ablation-hyperparameters.md": recompute every number in both paper tables from the artifacts and compare row by row.
# Usage (repo root): D:\Python\python.exe "Full Experiments/code/verify_method_doc.py"
import io
import json
import os
import sys

R = os.path.join("Full Experiments", "results")
DOC = os.path.join('Initial submission', 'Full improvement experiment', 'revision_experiment_report-methods-ablation-hyperparameters.md')
t = io.open(DOC, encoding="utf-8").read()
bad = 0


def L(name):
    with io.open(os.path.join(R, name), encoding="utf-8") as fh:
        return json.load(fh)


def chk(name, ok, detail=""):
    global bad
    if not ok:
        bad += 1
    print("%-52s %s %s" % (name, "OK  " if ok else "FAIL", detail))


def f4(v):
    return ("%.4f" % v).replace("-", "\u2212")


def s4(v):
    return ("%+.4f" % v).replace("-", "\u2212")


def mean(xs):
    return sum(xs) / len(xs)


rows = [l.rstrip("\n").split("\t") for l in io.open(os.path.join(R, "hp_metrics.tsv"), encoding="utf-8")]
H = {k: n for n, k in enumerate(rows[0])}
hp = [r for r in rows[1:] if r[H["dataset"]] == "all_2type_paper"]
t3 = [r for r in rows[1:] if r[H["dataset"]] == "all_3type_paper"]


def col(rs, key):
    return [float(r[H[key]]) for r in rs]


# --- Table 3 ---
base3 = [r for r in t3 if r[H["dir"]] in ("2", "5", "6")]
no_text = [r for r in t3 if r[H["no_text"]] == "True"]
attn = [r for r in t3 if r[H["ctx"]] == "attention"]
rd = L("t36_redraw.json")["table3_relation_ablation"]["arms"]
t76 = L("t76_result.json")["blocks"]

want = {
    "w/o text features": (mean(col(no_text, "macro_f1")), mean(col(no_text, "acc")), mean(col(no_text, "auroc"))),
    "w/o e_write": (rd["M0|3t|no_ewrite"]["macro_f1"]["mean"], rd["M0|3t|no_ewrite"]["acc"]["mean"],
                    rd["M0|3t|no_ewrite"]["auroc"]["mean"]),
    "w/o e_about": (rd["M0|3t|no_eabout"]["macro_f1"]["mean"], rd["M0|3t|no_eabout"]["acc"]["mean"],
                    rd["M0|3t|no_eabout"]["auroc"]["mean"]),
    "w/o e_review": (rd["M0|3t|no_ereview"]["macro_f1"]["mean"], rd["M0|3t|no_ereview"]["acc"]["mean"],
                     rd["M0|3t|no_ereview"]["auroc"]["mean"]),
    "attention aggregation (replacing mean pooling)":
        (mean(col(attn, "macro_f1")), mean(col(attn, "acc")), mean(col(attn, "auroc"))),
    "TrustReview (Full Model)": (mean(col(base3, "macro_f1")), mean(col(base3, "acc")), mean(col(base3, "auroc"))),
}
for name, (m, a, u) in want.items():
    line = "| %s | %s | %s | %s |" % (name, f4(m), f4(a), f4(u))
    chk('Table 3 %s → %s / %s / %s' % (name, f4(m), f4(a), f4(u)), line in t)

# The paired difference is no longer listed separately (the project team only wants one table), but the numbers must still appear in the conclusion sentences of the text
diffs = {"w/o text features": s4(t76["t76_notext"]["delta_mean"]),
         "w/o e_write": s4(rd["M0|3t|no_ewrite"]["delta_vs_base"]["mean"]),
         "w/o e_about": s4(rd["M0|3t|no_eabout"]["delta_vs_base"]["mean"]),
         "w/o e_review": s4(rd["M0|3t|no_ereview"]["delta_vs_base"]["mean"]),
         "w/o attention aggregation": s4(t76["t76_attn"]["delta_mean"])}
for name, d in diffs.items():
    chk('Paired difference %s = %s written in the main text' % (name, d), d in t)
chk('Paired difference table deleted (only one paper table remains)', '| Ablation | Paired difference |' not in t and '95% interval | interpretation |' not in t)
chk('The interval for the attention row is still in the main text',
    "[%s, %s]" % (f4(t76["t76_attn"]["ci95_by_paper"][0]), s4(t76["t76_attn"]["ci95_by_paper"][1])) in t)
chk('The interval for the text ablation row is still in the body',
    "[%s, %s]" % (f4(t76["t76_notext"]["ci95_by_paper"][0]),
                  f4(t76["t76_notext"]["ci95_by_paper"][1])) in t)

# Block 2's 5-seed full model (the three numbers given in the main text)
full5 = rd["M0|3t"]
chk('Block 2 5-seed full model 0.7185 / 0.7353 / 0.8033',
    all(x in t for x in [f4(full5["macro_f1"]["mean"]), f4(full5["acc"]["mean"]),
                         f4(full5["auroc"]["mean"])]),
    "%s / %s / %s" % (f4(full5["macro_f1"]["mean"]), f4(full5["acc"]["mean"]), f4(full5["auroc"]["mean"])))

# --- Hyperparameter table ---
KNOBS = [("lr", 'Learning rate', ["0.001", "0.006", "0.01"]),
         ("dropout", "dropout", ["0.2", "0.7"]),
         ("wd", 'Weight decay', ["0.0", "0.01"]),
         ("hidden", 'Hidden dimension', ["32", "96", "128"]),
         ("batch", 'Batch size', ["64", "256"]),
         ("layers", 'number of layers', ["1", "3"]),
         ("mp", 'Meta-path max length', ["2", "6"])]
n_cells = 0
for key, name, values in KNOBS:
    for v in values:
        sel = [r for r in hp if r[H[key]] == v]
        line = "| %s | %s | %s | %s | %s |" % (name, v, f4(mean(col(sel, "macro_f1"))),
                                              f4(mean(col(sel, "acc"))), f4(mean(col(sel, "auroc"))))
        n_cells += 1
        chk('Hyperparameter %s=%s (n=%d)' % (name, v, len(sel)), line in t,
            "%s / %s / %s" % (f4(mean(col(sel, "macro_f1"))), f4(mean(col(sel, "acc"))),
                              f4(mean(col(sel, "auroc")))))
m4 = L("t21_main_table.json")["summary"]["M4"]
chk('Default-tier reference row = main table M4 (%d seed)' % m4["n_seeds"],
    '| Default setting (main table M4) | — | %s | %s | %s |'
    % (f4(m4["argmax_macro_f1"]["mean"]), f4(m4["argmax_acc"]["mean"]),
       f4(m4["argmax_auroc"]["mean"])) in t)

# --- Two appendix blocks ---
sb = L("t36_redraw.json")["setting_table_blocks"]["blocks"]
for name, key in [('70/15/15 (main setting)', 'all_2type_paper (main setting, same 3 seeds)'),
                  ("60/20/20", "all_2type_paper_r6020"), ("80/10/10", "all_2type_paper_r8010")]:
    line = '| Training set ratio | %s | %s | %s |' % (name, f4(sb[key]["acc"]["mean"]), f4(sb[key]["auroc"]["mean"]))
    chk('Train set ratio %s' % name, line in t)
for name, key in [('all-MiniLM-L6-v2 (384-dim)', "enc_minilm"), ('bge-base-en-v1.5 (768-dim)', "enc_bgebase"),
                  ('bge-large-en-v1.5 (1024-dim)', "enc_bgelarge")]:
    line = '| Text encoder | %s | %s | %s |' % (name, f4(sb[key]["acc"]["mean"]), f4(sb[key]["auroc"]["mean"]))
    chk('Encoder %s' % name, line in t)

# Style and conventions (section 5 is citable literature; en dashes in page ranges of English entries are academic convention and exempt from checks)
_REF = """## V. These papers can be cited directly
"""
body = t.split(_REF)[0] if _REF in t else t
chk('Body text has no repository paths or internal IDs (except the verification index)',
    not any(x in body for x in ["Full Experiments", "results/", ".json", ".py",
                                "t21_", "t36_", "t76_", "run "]))
chk('No jargon "arm"', 'Arm' not in t)
chk('No dashes (em dashes)', "——" not in t)
chk('No en dashes (ranges in Chinese body text are uniformly written as "to")', "\u2013" not in body,
    'Occurs %d times in the body text' % body.count("\u2013"))
chk('No bold markup in the full text (user requested removing all bold)', "**" not in t, 'Occurs in %d places' % t.count("**"))
chk('Em dash used only for table placeholders (no more than 4 places)', t.count("\u2014") <= 4, 'Occurs in %d places' % t.count("\u2014"))
chk('No bold markup in the full text (user requested removing all bold)', "**" not in t, 'Occurs in %d places' % t.count("**"))
chk('Fixed sentence patterns without AI flavor (not...but.../it is worth noting/in summary)',
    not any(x in t for x in ['It is worth noting that', 'In summary', 'Not merely', 'but rather', 'Let us', 'in-depth discussion']))
chk('State explicitly that ablation and main table are not horizontally comparable', 'Do not with Table 2' in t or 'Cannot be compared across' in t)
chk('The hyperparameter table states that the reference line is 0.9346 of M4 in the main table',
    "0.9346" in t and 'The default-tier row is the 10 seeds of main table M4' in t)
chk('The method is 4 places, the associated ones are 3 places', '4 places' in t and ('3 places' in t or 'Three places' in t))
chk('The two tables have the same number of columns', t.count("| Model Configuration | Macro-F1 | Accuracy | AUC |") == 1
    and t.count('| Knob | Value | Macro-F1 | Accuracy | AUC |') == 1)
chk('Section 2 has a brief explanation of "why lower than the original draft" (one paragraph, no table)',
    '7 to 9 lower than the original manuscript' in t and '| Source of difference |' not in t)
chk('Key points in the notes covering the differences in definitions (partition / reporting / F1 definition / residual)',
    all(x in t for x in ['row-level split 7:2:1', 'Grouped by paper 70/15/15', 'Maximum value', "Micro-F1", 'Residual']))
chk('Corroborating evidence in the notes that the two sides of the text-removal part match',
    'Original manuscript AUC 50.88, ours 0.5003' in t)

print("""
FAIL total %d items; Table 3 six rows + paired differences five rows + hyperparameters %d cells + appendix 6 rows; document %d lines"""
      % (bad, n_cells, len(t.split("\n"))))
sys.exit(1 if bad else 0)
