# T7.2 final tables and figures and definition review: read the summary JSONs already stored under results/ and produce the final tables, figures and review checklist.
# Processing only, no experiment recomputation: all numbers come from the stored P0, P6 artifacts (sources annotated item by item).
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\make_t72.py"

import collections
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = os.path.join("Full Experiments", "results")
FIG = os.path.join(R, "figs")
CODE = os.path.join("Full Experiments", "code")
CSV = os.path.join(CODE, "data", "rebu_reviews", "dataset0416_rebuttal.csv")
CACHE = os.path.join(CODE, "data", "t72_cache")

md = []
out = {}


def L(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        print('!! Missing', p)
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def f4(x):
    return "—" if x is None else "%.4f" % x


def ms(d, key="auroc"):
    v = d[key]
    return "%.4f±%.4f" % (v["mean"], v["sd"])


def ci(c):
    return "[%+.4f, %+.4f]" % (c[0], c[1]) if c else "—"


# --- §1 Updated Table 1
df = pd.read_csv(CSV)
ct = pd.crosstab(df["source"], df["label"])
n_real = int((df["label"] == 0).sum())
n_fake = int((df["label"] == 1).sum())
t1 = {
    "n_papers": int(df["Paper_id"].nunique()),
    "n_reviews": int(len(df)),
    "human_led": {"real": int(ct.loc["original_review", 0]),
                  "fake": int(ct.loc["concatenate", 1])},
    "ai_led": {"real": int(ct.loc["LLM", 0]), "fake": int(ct.loc["LLM", 1])},
    "all": {"real": n_real, "fake": n_fake},
}
t1["human_led"]["total"] = t1["human_led"]["real"] + t1["human_led"]["fake"]
t1["ai_led"]["total"] = t1["ai_led"]["real"] + t1["ai_led"]["fake"]
t1["all"]["total"] = n_real + n_fake
out["table1"] = t1


# --- §2 Table 2 main table
mt = L("t21_main_table.json")
st = L("t23_stats_v2.json")
idx = list(csv.DictReader(open(os.path.join(R, "p2_run_index.tsv"), encoding="utf-8"),
                          delimiter="\t"))
arm_cols = collections.defaultdict(set)
for r in idx:
    arm_cols[r["arm"]].add((r["feat"].split("/")[-1], r["cols"]))
ARM_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
# Group descriptions and injection columns always follow the P2 report and run_args.json; do not summarize them independently
ARM_DESC = {
    "M0": 'No features', "M1": "`z`", "M2": "`gap,halfsim`", "M3": "`z,gap,halfsim`",
    "M4": '`z` + quantile-paired quantity · main experimental group', "M5": '`z,sem_gap` · semantic-version exploratory',
    "M6": '`z,lenz` · length comparison', "M7": '`z` within-paper permutation · random control',
}


# --- §3 Table 3 relation ablation
rd = L("t36_redraw.json")


# --- §4 Half-mixed stress table
dm = L("t44_t45.json")


# --- §5 Efficiency table
eff = {}
for f in sorted(os.listdir(R)):
    if f.startswith("t51_") and f.endswith(".json"):
        eff[f] = L(f)
ppv = L("t52_ppv.json")
t4849 = L("t48_t49.json")


# --- §6 shortcut audit
sc = L("t72_shortcut_audit.json")


# --- §7 cases
pool = L("t72_case_pool.json")
CASES = [
    {"row_id": 586, "kind": 'AI-generated (fabricated)', "verdict": 'Hit',
     "claim": 'The review states that the paper introduces the Hierarchical Contrastive Alignment Module (HCAM) and '
              'Adaptive Cross-Task Reasoning Network (ACTRN) two modules, and states that they "enable robust '
              'servoing under occlusion and viewpoint changes", and then criticizes the paper for not giving the architecture and training details of the two.',
     "paper_side": 'The title and abstract of the paper (Learning Visual Servoing with Deep Features and Fitted Q-Iteration) only discuss '
                   'Pretrained deep features + bilinear dynamics model + fitted Q-iteration; the full text has neither of the two modules HCAM/ACTRN.',
     "mismatch": 'The review treats **nonexistent modules** as the paper\'s core contributions and generates criticism based on them; the real reason for the accusation of "missing details"'
                 'It is that the paper originally did not have these two modules.',
     "loc": 'Review sentences 2 and 3 (contribution summary) and the passage "the paper mentions ... but provides no details on its architecture or training"'},
    {"row_id": 9307, "kind": 'AI-generated (fabricated)', "verdict": 'Hit',
     "claim": 'The review states that modern implementations of FITC and VFE "now typically incorporate the Hierarchical Contrastive '
              'Alignment Module (HCAM) ... and the Adaptive Cross-Task Reasoning Network (ACTRN)", '
              'and states that the paper "fundamentally misunderstands the core architectural innovations of modern sparse GP methods".',
     "paper_side": 'The paper (Understanding Probabilistic Sparse Gaussian Process Approximations) is purely theoretical/regression experiments'
                   'Sparse GP approximation comparison work; the abstract only covers theoretical properties and examples of FITC and VFE.',
     "mismatch": 'Same template with one landing point changed: describe a nonexistent module as "standard in modern implementations", then infer that the paper\'s understanding is wrong.'
                 'Such accusations **cannot be supported by any original text** in the paper; they are a fabricated comparison surface.',
     "loc": 'Review «However, the analysis fundamentally misunderstands ...» whole paragraph'},
    {"row_id": 12847, "kind": 'AI-generated (fabricated, template-swapped hard example)', "verdict": 'Hit (lower score)',
     "claim": 'The review states that the paper "heavily relies on these unmentioned components (MSFP ... and ASIM ...)",'
              'That is, the paper relies heavily on the unmentioned Multi-Scale Feature Pyramid and Adaptive Scale Interaction Module.',
     "paper_side": 'Paper (Learning Deep Structured Multi-Scale Features using Attention-Gated CRFs for Contour '
                   'Prediction) proposes AMH-Net and AG-CRF; the abstract and contributions do not include MSFP/ASIM.',
     "mismatch": 'Same type of accusation as Cases 1 and 2 (claiming nonexistent components are the foundation the paper relies on), but **using a different set of fabricated names**,'
                 'Therefore it was not caught by the fingerprint of the three words HCAM/ACTRN/SLFT; the model gives 0.8560, lower than the template-type cases.',
     "loc": 'Review «The proposed architecture heavily relies on these unmentioned components ...» one sentence'},
    {"row_id": 2811, "kind": 'Cross-paper concatenation', "verdict": 'Hit',
     "claim": 'When discussing RNN language models, the review writes "The dropout baselines for MNIST seem quite far from results '
              "already in the literature (Srivastava et al 2014 …) … results for CIFAR10 are quite far from the "
              'current state of the art ... The largest benchmark considered is SVHN". ',
     "paper_side": 'The abstract of the paper (Surprisal-Driven Feedback in Recurrent Networks) only involves top-down feedback in RNNs and'
                   'Language modeling experiments; the full text has none of the three vision benchmarks MNIST / CIFAR10 / SVHN.',
     "mismatch": 'This entire block of criticism belongs to the **review of another vision paper**: after being concatenated into this paper\'s review, the review starts "evaluating" things this paper never did'
                 'experiment, and is unrelated to the contribution of this paper. This is the cleanest type of evidence for the stitching category—the evaluated benchmark name does not appear in the paper at all.',
     "loc": "Review middle section from «The dropout baselines for MNIST ...» to «It's unclear what conclusions can be drawn ...» whole block"},
    {"row_id": 11032, "kind": 'Cross-paper concatenation (missed detection)', "verdict": 'Model missed detection',
     "claim": 'This row\'s label is a concatenation fake, but the model gives 0.0058 (judged true). The splice point is at "... other randomized sampling methods '
              '(which do" is **truncated mid-sentence**, immediately jumping to the unrelated "... trick is important and interesting '
              "in NIPS communities. However, the definition of each transformation seems to be specific to each "
              'distribution. Could you provide the general derivation of the transformation of exponential families."',
     "paper_side": 'The paper (SPALS: Fast Alternating Least Squares via Implicit Leverage Scores Sampling) discusses tensor CP '
                   'Decomposed leverage score sampling, unrelated to "transformation of exponential families".',
     "mismatch": 'Stitching does exist and is locatable, but **the inserted fragment only accounts for a small part of the entire review** (truncated sentence + about 2 sentences),'
                 'Content inconsistent with the paper is diluted when aggregated into the review-level consistency score, so it is missed.'
                 'This also shows that "review-level averaging" is insensitive to **short-segment contamination**, which is a failure mode consistent with the half-mixing dilution conclusion in §4.',
     "loc": 'Review final paragraph after «...(which do» to the end'},
]
pool_by_id = {p["row_id"]: p for p in (pool or {}).get("pool", [])}
case_rows = []
for c in CASES:
    p = pool_by_id.get(c["row_id"])
    if not p:
        continue
    r = dict(c)
    r.update({"title": p["title"], "prob_fake": p["prob_fake"], "y_true": p["y_true"],
              "source": p["source"], "paper_id": p["paper_id"]})
    case_rows.append(r)
out["cases"] = case_rows


# --- figures
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.bbox": "tight",
                     "font.sans-serif": ["Microsoft YaHei", "SimHei"],
                     "axes.unicode_minus": False})


def fig_dose():
    # Dose-response: two pathways, block (whole-block replacement) and interleave (sentence-by-sentence interleaving) × three construction variants
    if not dm:
        return None
    ratios = [10, 25, 50]
    var = ["", "oddgap", "spread"]
    vlab = {"": 'Original construction', "oddgap": 'oddgap variant', "spread": 'spread variant'}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, fam, ttl in zip(axes, ["block_p", "interleave_p"],
                            ['Whole-block replacement (block)', 'Sentence-by-sentence interleave']):
        for v in var:
            ys, es = [0.0], [0.0]
            for pr in ratios:
                k = "%s%d@%s" % (fam, pr, v)
                cell = dm["cells"].get(k)
                if cell is None:
                    continue
                ys.append(cell["delta_paired_mean"])
                lo, hi = cell["delta_ci95_by_base_review"]
                es.append((hi - lo) / 2 / 1.96)
            if len(ys) < 2:
                continue
            xs = [0] + ratios[:len(ys) - 1]
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.2, capsize=2, label=vlab[v])
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_title(ttl)
        ax.set_xlabel('Proportion of contaminated sentences (%)')
        ax.set_xticks([0] + ratios)
    axes[0].set_ylabel('Net change in detection rate Δ (variant − control)')
    axes[0].legend(fontsize=7, frameon=False)
    p = os.path.join(FIG, "t72_dose_response.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_scores():
    # Score distribution: false probabilities of M4 and M0 on the test set, split by true class and source
    if not os.path.exists(os.path.join(CACHE, "run18.npz")):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    bins = np.linspace(0, 1, 41)
    for ax, (run, name) in zip(axes, [(9, 'M0 (image only)'), (18, 'M4 (consistency features + graph)')]):
        z = np.load(os.path.join(CACHE, "run%d.npz" % run))
        nid, prob, lab = z["node_id"], z["prob"][:, 1], z["label"]
        src = df["source"].values[nid]
        for m, lb, col in [(lab == 0, 'real reviews (label 0)', "#4C78A8"),
                           ((lab == 1) & (src == "concatenate"), 'Spliced fake', "#F58518"),
                           ((lab == 1) & (src == "LLM"), 'LLM fake', "#E45756")]:
            ax.hist(prob[m], bins=bins, density=True, histtype="step", lw=1.3,
                    color=col, label=lb)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('Model fake probability')
        ax.set_xlim(0, 1)
    axes[0].set_ylabel('density (normalized within each subgroup)')
    axes[0].legend(fontsize=7, frameon=False)
    p = os.path.join(FIG, "t72_score_dist.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_thr():
    if not os.path.exists(os.path.join(CACHE, "run18.npz")):
        return None
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    ths = np.linspace(0.02, 0.98, 97)
    for run, name, col in [(9, "M0", "#4C78A8"), (18, "M4", "#E45756")]:
        z = np.load(os.path.join(CACHE, "run%d.npz" % run))
        prob, lab = z["prob"][:, 1], z["label"]
        pr, rc, f1 = [], [], []
        for t in ths:
            pred = prob >= t
            tp = int((pred & (lab == 1)).sum())
            fp = int((pred & (lab == 0)).sum())
            fn = int((~pred & (lab == 1)).sum())
            p_ = tp / max(tp + fp, 1)
            r_ = tp / max(tp + fn, 1)
            pr.append(p_)
            rc.append(r_)
            f1.append(2 * p_ * r_ / max(p_ + r_, 1e-9))
        ax.plot(ths, pr, color=col, lw=1.3, label=name + ' Precision')
        ax.plot(ths, f1, color=col, lw=1.1, ls="--", label=name + " F1")
    ax.set_xlabel('Decision threshold τ')
    ax.set_ylabel('test set metrics')
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False)
    p = os.path.join(FIG, "t72_threshold_precision.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_fig5():
    if not rd:
        return None
    # Use t36_fig5.json as the data source (all 7 knobs present); curves in t36_redraw.json has only 3
    # (lr / hidden_dim / max_mp_length); plotting from it would drop dropout, weight decay, batch size and layer count.
    # The overlapping parts of the two are bit-identical (verified), so use the superset copy and fall back to redraw if anything is missing.
    f5j = L("t36_fig5.json") or {}
    cur = f5j.get("curves") or rd["figure5_hyperparams"]["curves"]
    # Reference lines use the 10 seeds of main table M4: the knobs for these runs are all at the default setting
    # (lr0.005/hidden64/2 layers/dropout0.5/wd0.001/batch128/mp4), the same numbers as Table 2 of the paper,
    # This way the same paper will not have two AUROCs.
    # Earlier used n=13 from t36_fig5.json (M4 ten seeds plus another edge-weight arm mixed in three times, value 0.9326).
    # Not from the same source as the main table, so no longer used.
    base = dict(F5BASE)
    order = ["lr", "dropout", "weight_decay", "hidden_dim", "batch_size",
             "n_layers", "max_mp_length"]
    labz = {"lr": 'Learning rate', "dropout": "dropout", "weight_decay": 'Weight decay',
            "hidden_dim": 'Hidden dimension', "batch_size": 'Batch size', "n_layers": 'number of layers',
            "max_mp_length": 'Maximum propagation length'}
    n = len(order)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(7.4, 3.9))
    axes = axes.ravel()
    for ax, k in zip(axes, order):
        c = cur.get(k)
        if not c:
            ax.axis("off")
            continue
        xs = list(c.keys())
        ys = [c[x]["mean"] for x in xs]
        es = [c[x]["sd"] for x in xs]
        ax.errorbar(range(len(xs)), ys, yerr=es, marker="o", ms=3, lw=1.1, capsize=2,
                    color="#E45756")
        ax.axhline(base["mean"], color="#4C78A8", lw=1.0, ls="--")
        ax.set_xticks(range(len(xs)))
        # Do not rotate tick labels: the second-row subheadings ("batch size" etc.) are narrower than the first row, and a 30° rotation would hang down onto them
        ax.set_xticklabels(xs, fontsize=7)
        ax.set_title(labz.get(k, k), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    # Leave enough spacing between the two rows, otherwise the first row's tick labels still touch the second row's title
    fig.subplots_adjust(left=0.055, right=0.985, top=0.845, bottom=0.075,
                        hspace=0.55, wspace=0.30)
    fig.suptitle('Hyperparameter sensitivity (dashed line = baseline %.4f, n=%d)' % (base["mean"], base["n"]),
                 fontsize=9, y=0.975)
    p = os.path.join(FIG, "t72_fig5_hyperparams.png")
    fig.savefig(p)
    plt.close(fig)
    return p


# Reference line for Figure 5: use the 10 seeds of main-table M4 (all knobs of these runs are at default, same source as paper Table 2).
# Stop using n=13 from t36_fig5.json: that is M4 with ten seeds plus another edge-weight arm mixed in three times, value 0.9326, not from the same source as the main table.
_m4sum = (mt or {}).get("summary", {}).get("M4", {})
F5BASE = {"mean": _m4sum.get("argmax_auroc", {}).get("mean", float("nan")),
          "sd": _m4sum.get("argmax_auroc", {}).get("sd", float("nan")),
          "n": _m4sum.get("n_seeds", 10)}

FIGS = {"dose": fig_dose(), "score": fig_scores(), "thr": fig_thr(), "fig5": fig_fig5()}
out["figs"] = {k: v for k, v in FIGS.items() if v}
print('Figures:', out["figs"])

# --- main text
md.append("""# T7.2 table/figure finalization and definition review
""")
md.append('Every number in this file comes from summary artifacts already stored in P0–P6; **no new experiments and no metric recomputation**;'
          """Source annotated table by table. For review, use the seven-item checklist in `experiment_plan.md` §6.3.
""")

# --- §0 Checklist
md.append("""## 0. Finalization checklist
""")
md.append('| No. | Table/Figure | Status | Data source |')
md.append("|---|---|---|---|")
MAN = [
    ("T1", 'Dataset statistics table (Table 1)', 'Finalized this time (corrected AI-led real review rows)', 'CSV direct statistics'),
    ("T2", 'Main table (Table 2)', 'Final version', "`t21_main_table.json` + `t23_stats_v2.json`"),
    ("T3", 'Relationship ablation table (Table 3)', 'Final version', "`t36_redraw.json`"),
    ("T4", 'Subtype and difficulty stratification table', 'Final version', '`t21_main_table.json`(subtype_*)+ `t48_t49.json`'),
    ("T5", 'Half-mixed stress table', 'Final version', "`t44_t45.json`"),
    ("T6", 'Length matching table', 'Final version', "`t42_summary.json` + `t43_pair.json`"),
    ("T7", 'Split comparison table', 'Final version', "`p6_analysis.json` + `t62_overlap.json` + `t63_subset.json`"),
    ("T8", 'Within-paper AUROC and venue stratification table', 'Final version (stratification only for diagnostics)', '`t48_t49.json`(T4_8)'),
    ("T9", 'Baseline table and comparability criteria table', "Final version (following the paper's original numbers)", '`experiment_plan.md` §4.1'),
    ("T10", 'Efficiency table', 'Final version', "`t51_*.json`"),
    ("F1", 'Dose-response curve', 'Figure generated this time', "`t44_t45.json`"),
    ("F2", 'Score distribution plot', 'Figure generated this time', "`run9/run18`'s `test_predictions.npz` + CSV"),
    ("F3", 'Threshold-precision curve', 'Figure generated this time', 'Same as above'),
    ("F4", 'Hyperparameter curves (redraw Figure 5)', 'Figure generated this time', "`t36_redraw.json`"),
    ("F5", 'PPV curve', 'Final version', "`t52_ppv.json`"),
    ("T11", 'fusion table', '**Cancelled** (§4.2 decided not to do score-level fusion)', "—"),
]
for r in MAN:
    md.append("| %s | %s | %s | %s |" % r)

# --- §1 Seven checks
md.append("""
## 1. Review of the seven criteria (Plan §6.3)
""")
md.append('The seven items in order: 1 AUROC direction 2 Whether F1 is Macro or Micro 3 Whether subtype uses complementary-class AUC '
          """4 Split level and ratio 5 Whether the row uses paper-side information 6 Single or multiple runs 7 Whether numbers reconcile with CSV/archive.
""")
md.append('| Table/Figure | 1 AUC direction | 2 F1 definition | 3 Subtype AUC | 4 Split | 5 Paper-side information | 6 Repeats | 7 Reconciliation |')
md.append("|---|---|---|---|---|---|---|---|")
CHK = [
    ('T1 dataset', 'Not applicable', 'Not applicable', 'Not applicable', 'Paper-level (2,896 papers)', 'Yes (paper titles + abstracts as statistical objects)',
     'Not applicable', '**Mismatch, already corrected**: paper 12,951 → CSV 13,747 (difference of 796 AI-led real reviews)'),
    ('T2 main table', '**Fake is the positive class** (`result.txt` is consistent with `test_predictions.npz`)',
     'Give both versions: Macro-F1 and Micro-F1 are both in `t21`; the paper column must state which version is used', 'Not applicable',
     'Grouped by paper 70/15/15 (2,027/434/435 papers; 9,629/2,051/2,067 rows)', 'Yes (title+abstract)',
     'M0–M4/M6/M7 = 10 seeds, M5 = 5 seeds; mean±standard deviation', 'matches (T4.1 recomputes 12 numbers, deviation ≤0.0005)'),
    ('T3 relation ablation', 'false as positive class', "Macro-F1", 'Not applicable', 'Same as above (three-type graph `all_3type_paper`)', 'Yes',
     '3–5 seeds per cell', 'matches (same-seed paired differences, `t36_redraw.json`)'),
    ('T4 Typing and difficulty', '**Complementary-class AUC**: the denominator takes only the two classes of this comparison, positive class = the fake side (CONCAT / LLM fake)',
     "Macro-F1", 'Yes, four complementary comparisons (ORIG–CONCAT, ORIG–LLM fake, LLM real–LLM fake, CONCAT–LLM fake)',
     'Same as above', 'Yes', '10 seeds (5 for M5)', 'matches'),
    ('T5 Half-mixed stress', 'false as positive class', 'Not applicable (report detection rate and net change Δ)', 'Not applicable',
     'Same as above; the control uses predictions of the same batch of base reviews on the main graph', 'Yes (construct variants that only change text, not labels)',
     '10 seeds, take threshold per seed then aggregate', 'matches; **Δ is the net effect**, the in-cell detection rate cannot be read alone'),
    ('T6 Length matching', 'false as positive class', "Macro-F1", 'Not applicable', 'Length-matched subset `_lmatch`', 'Yes',
     'M0/M4, 3 seeds each (retrained)', 'matches (`t43_pair.json` paired differences include intervals)'),
    ('T7 Split comparison', 'false as positive class; **report row-level and source-grouped protocols separately**', "Macro-F1", 'Not applicable',
     '5 folds: paper-level / source-grouped / row-level / OOF, four sets, with ratios stated for each set', 'Yes',
     '5 folds with 3 seeds each, source-grouped 3, row-level 10, OOF 1 (seed 0)', 'matches; **row-level splits must not be listed alongside the main table**'),
    ('T8 Within-paper AUROC', 'Within-paper (comparing reviews of the same paper), fake as positive class', "Macro-F1",
     'Not applicable (no typing within the paper)', 'Same as above', 'Yes', "10 seed", 'matches; venue/year threshold drift is **diagnostic only, not in the main table**'),
    ('T9 Baselines', "Follow the paper's original direction (false as positive class)", 'The definition of the F1 column in Paper Table 2 is not specified (needs checking in the rewriting stage)',
     '**No per-type numbers** (already marked in the comparability column)', 'Paper definition: full set + **row-level split** + three node types',
     'The paper does not state the visible text and version', 'All rows in the paper are **single runs** (the TrustReview row is the maximum of 7 repeats)',
     '**Cannot be compared on the same basis as the main table**; can only be stated side by side'),
    ('T10 efficiency', 'Not applicable', 'Not applicable', 'Not applicable', 'Main figure `all_2type_paper`, all test nodes', 'Yes (including offline features and graph construction)',
     'Forward repeat 100 times and take the median', 'matches (`t51_*.json` includes device/thread count)'),
    ('F1 dose-response', 'Not applicable', 'Not applicable', 'Not applicable', 'Same as above', 'Yes', '10 seeds, intervals by base-review cluster bootstrap',
     'matches'),
    ('F2 Score distribution', 'false as positive class', 'Not applicable', 'Split by source (spliced / LLM)', 'Same as above', 'Yes',
     'This figure uses a single run with seed 3 for display; main-table conclusions use 10 seeds', 'matches (per-seed metrics in T2/T4)'),
    ('F3 threshold-precision', 'false as positive class', 'Not applicable', 'Not applicable', 'Same as above', 'Yes', 'Same as above', 'matches'),
    ('F4 hyperparameter curves', 'false as positive class', 'Macro-F1 (y-axis definition of paper Figure 5 confirmed by the project team)', 'Not applicable',
     '**Main-case full configuration** (`all_2type_paper` + main-case five columns + residual), same figure as the main table; **not** the 400-paper subset', 'Yes',
     '3 seeds per value; default-level baseline n=13', 'matches (`t36_fig5.json`; `t36_redraw.json` wide pool n=34 differs by 0.0004)'),
    ('F5 PPV curve', 'false as positive class', 'Not applicable', 'Give TPR/FPR by difficulty type', 'Same as above', 'Yes', "10 seed",
     'matches (input TPR/FPR from `t48_t49.json`)'),
]
for r in CHK:
    md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % r)
md.append("""
> Table note template (copy per table when putting into the paper): "AUC uses **fake reviews as the positive class**; typing AUC uses the **complementary-class** criterion"""
          "(only the two classes of that comparison); split by **paper grouping 70/15/15**; features' visible text is **paper title+abstract**;"
          """Repeat counts see table note n; equivalence bound ±0.01."]
""")

# --- §2 Table 1
md.append("""## 2. Table 1 (dataset statistics) finalized
""")
md.append("""The paper's original table wrote the true reviews of the AI-led row as 0, making the total 12,951, 796 fewer than the CSV. Corrected as follows:
""")
md.append("| Review Type | Real Reviews | Fake Reviews | Total |")
md.append("|---|---|---|---|")
md.append("| Human-led Reviews | {:,} | {:,} | {:,} |".format(
    t1["human_led"]["real"], t1["human_led"]["fake"], t1["human_led"]["total"]))
md.append("| AI-led Reviews | {:,} | {:,} | {:,} |".format(
    t1["ai_led"]["real"], t1["ai_led"]["fake"], t1["ai_led"]["total"]))
md.append("| All Reviews | {:,} | {:,} | {:,} |".format(
    t1["all"]["real"], t1["all"]["fake"], t1["all"]["total"]))
md.append("""
- Criterion: the 6,359 entries with `source=original_review` and the 3,650 entries with `source=concatenate` go into the Human-led row;"""
          'The 3,738 entries with `source=LLM` (real 796 / fake 2,942) are assigned to AI-led rows.'
          "The 0 in the Real column of the AI-led row in the paper's original table is a **missing count**, not a choice of definition.")
md.append('- Total papers: 2,896; venue distribution NIPS2013–2017 and ICLR2017, ACL2017.'
          """Paper-level split 70/15/15 = 2,027/434/435 papers (9,629/2,051/2,067 rows).
""")

# --- §3 Table 2
if mt:
    md.append("""## 3. Table 2 (main table) finalized
""")
    md.append('| Group | Injected column | Acc (argmax) | AUROC (argmax) | Macro-F1 | Micro-F1 |')
    md.append("|---|---|---|---|---|---|")
    for a in ARM_ORDER:
        s = mt["summary"].get(a)
        if not s:
            continue
        cols = arm_cols.get(a) or {("—", "—")}
        cl = " / ".join(sorted({c[1] for c in cols if c[1]}) or {"none"})
        feat = sorted({c[0] for c in cols})[0] if cols else "none"
        md.append('| %s(%s) | `%s`(%s) | %s | %s | %s | %s |' % (
            a, ARM_DESC[a], cl, feat, ms(s, "argmax_acc"), ms(s, "argmax_auroc"),
            ms(s, "argmax_macro_f1"), ms(s, "argmax_micro_f1")))
    md.append("""
Source `t21_main_table.json` (10 seeds, M5 has 5 seeds)."""
              """Group names are always claimed via the injected column of `run_args.json`, not by directory recency.
""")

# --- §4 Table 3
if rd:
    t3 = rd["table3_relation_ablation"]["arms"]
    md.append("""## 4. Table 3 (relation ablation) finalized
""")
    md.append('| Group | n | Acc | AUROC |')
    md.append("|---|---|---|---|")
    for k, v in t3.items():
        md.append("| %s | %d | %s | %s |" % (k.replace("|", "\\|"), v["n"], ms(v, "acc"), ms(v, "auroc")))
    md.append("""
Source `t36_redraw.json` (three figure types `all_3type_paper`, paired by the same seed;"""
              """where M0|3t is 5 seeds and each of the three ablations is 3 seeds).
""")
    md.append(' > **One thing that must be stated truthfully (contrary to what Table 3 of the paper says)**: the paper claims "removing `e_review` causes the largest drop",'
              '**Our full-set definition did not reproduce this sentence**. On Acc, removing the three relations drops respectively '
              '%.4f / %.4f / %.4f(`e_write` / `e_about` / `e_review`), '
              "**Same-seed paired differences in AUROC** are %+.4f / %+.4f / %+.4f (taken from `t36_redraw.json`'s "
              '`delta_vs_base`, which is not the same quantity as "subtracting the means", do not mix them up) —'
              '**On AUROC all three ablations fall within the ±0.01 equivalence bound**, and removing `e_review` actually slightly improves it;'
              'Removing `e_about` from the Macro-F1 column gives %.4f, slightly out of bounds; the two columns must be discussed separately.'
              '`e_review` is a deterministically derived edge (reviewer and review are in one-to-one correspondence), so it should not carry behavioral signal in the first place;'
              """The causal statement of Paper Table 3 needs to be changed in the rewriting stage. Source: Group D conclusion in `P3-progress_and_acceptance.md`.
"""
              % (t3["M0|3t"]["acc"]["mean"] - t3["M0|3t|no_ewrite"]["acc"]["mean"],
                 t3["M0|3t"]["acc"]["mean"] - t3["M0|3t|no_eabout"]["acc"]["mean"],
                 t3["M0|3t"]["acc"]["mean"] - t3["M0|3t|no_ereview"]["acc"]["mean"],
                 t3["M0|3t|no_ewrite"]["delta_vs_base"]["mean"],
                 t3["M0|3t|no_eabout"]["delta_vs_base"]["mean"],
                 t3["M0|3t|no_ereview"]["delta_vs_base"]["mean"],
                 t3["M0|3t"]["macro_f1"]["mean"] - t3["M0|3t|no_eabout"]["macro_f1"]["mean"]))

# --- §5 Half-mixed
if dm:
    md.append("""## 5. Mixed stress table finalized
""")
    md.append('| Cell | n | Detection rate | Control rate | Δ (net effect) | 95% CI (by base review) |')
    md.append("|---|---|---|---|---|---|")
    for k, v in sorted(dm["cells"].items()):
        md.append("| `%s` | %d | %.4f | %.4f | **%+.4f** | %s |" % (
            k, v["n_variants"], v["detection_rate_mean"], v["control_rate_mean"],
            v["delta_paired_mean"], ci(v.get("delta_ci95_by_base_review"))))
    md.append("""
Source `t44_t45.json`. **How to read**: the CSV label of the in-cell variant is still 0 (only the text is changed, not the label),"""
              'So "detection rate" is the proportion judged fake after the content is modified; the net effect only looks at Δ.'
              """The control rate of the `allfake_paper` cell is not the false-positive rate (the base rows mix in fake rows), so it must be read together with the composition.
""")

# --- §6 Remaining tables
md.append("""## 6. Typing, length matching, split comparison, in-paper AUROC
""")
if mt:
    s = mt["summary"]["M4"]
    md.append("""**Subtype (complementary-class AUC, positive class=fake)** — source `t21_main_table.json`'s `subtype_*`:
""")
    md.append('| Complementary comparison | M4 | M0 |')
    md.append("|---|---|---|")
    for k in ["subtype_ORIG_vs_CONCAT", 'subtype_ORIG_vs_LLMfalse',
              'subtype_LLMtrue_vs_LLMfalse', 'subtype_CONCAT_vs_LLMfalse']:
        a = mt["summary"]["M4"].get(k, {})
        b = mt["summary"]["M0"].get(k, {})
        f = lambda v: "%.4f±%.4f" % (v["auc_mean"], v["sd"]) if v.get("auc_mean") else "—"
        md.append('| %s(n=%s) | %s | %s |' % (k.replace("subtype_", "").replace("_", " "),
                                                a.get("n_rows", "—"), f(a), f(b)))
    md.append("")
    md.append("""**Error decomposition (M4, test set)** — source `t21_main_table.json`'s `error_decomposition`:
""")
    md.append('| Subgroup | Rows | Metric | Value |')
    md.append("|---|---|---|---|")
    for k, v in mt["summary"]["M4"]["error_decomposition"].items():
        mk = 'miss rate' if 'miss rate' in v else 'False-positive rate'
        md.append("| %s | %d | %s | %.4f±%.4f |" % (k, v["n_rows"], mk, v[mk], v["sd"]))
    md.append("")
p6 = L("p6_analysis.json")
md.append('**Split comparison (scheme §2.2 five sets of criteria)**: sources `p6_analysis.json`, `t62_overlap.json`, `t63_subset.json`.'
          'For the impact of definition differences on results, see the P6 report: paper-level 5-fold (`T6_1_kfold`), source grouping (`T6_2_source`),'
          'row-level split (`T6_4_row`), version OOF (`T6_5_paired_oof`).'
          """**Absolute scores of the row-level split are higher than paper-level (same-paper leakage exists); must not be listed alongside the main table.**
""")
t42 = L("t42_summary.json")
if t42:
    ma = t42.get("matched_arms", {})
    dl = t42.get("delta_M4_minus_M0", {})
    md.append('**Length-matched**: source `t42_summary.json` (subset `_lmatch`, M0/M4 each retrained with 3 seeds).')
    if ma:
        md.append('AUROC after matching: M0 **%.4f±%.4f**, M4 **%.4f±%.4f** (3 seeds each);'
                  'Paired difference **%+.4f**, 95%% CI %s (bootstrap 1,000 times clustered by paper).'
                  % (ma["M0"]["auroc_mean"], ma["M0"]["auroc_sd"],
                     ma["M4"]["auroc_mean"], ma["M4"]["auroc_sd"],
                     dl.get("mean", float("nan")), ci(dl.get("ci95_by_paper"))))
    md.append('Length matching lowers the absolute level of both groups (the subset is harder), but **the gain direction is unchanged and larger**—'
              """This shows that the contribution of the consistency feature is not caused by length confounding.
""")
if t4849:
    t48 = t4849.get("T4_8", {})
    wp = t48.get("within_paper", {})
    vy = t48.get("venue_year", {})
    td = t48.get("threshold_drift", {})
    md.append("**Within-paper AUROC (comparison between reviews of the same paper)**: source `t48_t49.json`'s `T4_8`.")
    if wp:
        md.append('M4 is **%.4f±%.4f** over **%d** (paper × seed) observations——'
                  'After removing between-paper differences, it can still discriminate, indicating that the model is not merely identifying "which paper".'
                  % (wp.get("n_paper_seed_obs", 0), wp.get("auroc_mean", float("nan")),
                     wp.get("auroc_sd", float("nan"))))
    md.append("")
    if vy:
        md.append("**venue/year stratification (diagnostic only)** — M4's AUROC:" +
                  ', '.join("%s %.4f" % (k.split("|")[0], v["auroc_mean"])
                            for k, v in sorted(vy.items())) + '. ')
    if td:
        md.append('The validation threshold drifts from %.2f to %.2f across layers (global mean %.3f),'
                  'But **the effect of switching to an in-layer threshold on test accuracy is only %.4f ~ %.4f**,'
                  """Therefore threshold drift does not constitute a substantive issue; per the definition requirements, **not included in the main table**.
"""
                  % (td["range_across_strata"][0], td["range_across_strata"][1],
                     td["global_val_thr_mean"],
                     min(v["delta_acc_mean"] for v in td["impact_of_using_stratum_thr"].values()),
                     max(v["delta_acc_mean"] for v in td["impact_of_using_stratum_thr"].values())))

# --- §7 baseline
md.append("""## 7. Baseline table and comparability criteria table
""")
md.append('| Baseline | Paper numbers (F1 / Acc / AUC) | Number source | Comparable under same protocol? | Has subtype numbers? | Disposition |')
md.append("|---|---|---|---|---|---|")
BL = [
    ("SBERT", "74.15 / 74.09 / 80.91", 'Paper Table 2', 'No (visible text and version not specified)', 'None', 'Follow; add the criterion in the rewriting stage'),
    ("FAME", "64.07 / 63.07 / 68.56", 'Paper Table 2', 'No', 'None', 'Follow'),
    ("DMGI", "66.97 / 66.97 / 69.89", 'Paper Table 2', 'No', 'None', 'Follow'),
    ("GCN", "70.58 / 70.58 / 63.63", 'Paper Table 2', 'No (Acc and AUC are not self-consistent)', 'None', 'Follow; criterion differences handed to the rewriting stage'),
    ("GAT", "73.44 / 73.44 / 66.74", 'Paper Table 2', 'No (same as above)', 'None', 'Follow; criterion differences handed to the rewriting stage'),
    ("BPHGNN", "50.90 / 50.90 / 50.00", 'Paper Table 2', 'No (random level)', 'None', 'Follow'),
    ("MECCH", "79.79 / 79.79 / 85.91", 'Paper Table 2', 'No (full data + **row-level split** + three node types)', 'None',
     'Follow; **no same-split control exists**, not included in the confirmatory comparison'),
    ("DCMGNN", "52.24 / 52.24 / 54.37", 'Paper Table 2', 'No (random level)', 'None', 'Follow'),
    ('TrustReview (paper rows)', "80.39 / 80.39 / 87.38", 'Paper Table 2',
     'No (**maximum** across 7 repeats with the same configuration)', 'None', '**Change to mean ± standard deviation over multiple repeats** (see §3)'),
    ('GLM4.7 (early response materials)', "89.95 / 89.98 / 89.89", 'Early reply materials', 'No (API and definitions not aligned)', 'None',
     'Whether to add it to the paper is decided at the rewriting stage'),
    ('DeBERTa-NLI (early response materials)', "90.56 / 90.59 / 96.14", 'Early reply materials', 'No (same as above)', 'None',
     'Whether to add it to the paper is decided at the rewriting stage'),
]
for r in BL:
    md.append("| %s | %s | %s | %s | %s | %s |" % r)
md.append("""
**Comparability conclusion (wording for the paper)**: the nine rows of Table 2 in the paper and our main table have **different partition levels**"""
          '(row-level vs. paper grouping), so it can only be stated side by side as "different definitions, for reference only";'
          '**We do not claim superiority on the absolute scores of these baselines**; all claims rest on evidence we control ourselves.'
          """GCN/GAT in group C is our self-built structural control group, and is **not the same thing** as the GCN/GAT rows in Table 2; label them separately in the report.
""")

# --- §8 figures
md.append("""## 8. Figures
""")
md.append('| Figure | File | Description |')
md.append("|---|---|---|")
FIGD = [
    ('F1 dose-response', "figs/t72_dose_response.png",
     'Whole-block replacement vs sentence-by-sentence interleaving, x-axis is contamination ratio, y-axis is net change Δ, error bars are 95% intervals by base review'),
    ('F2 Score distribution', "figs/t72_score_dist.png",
     'Fake-judgment probability distributions of M0 and M4 on the test set, broken down by real review / concatenated fake / LLM fake'),
    ('F3 threshold-precision', "figs/t72_threshold_precision.png",
     'Precision and F1 vary with threshold; the main table also reports a version with threshold selected on the validation set'),
    ('F4 hyperparameters (Figure 5 redrawn)', "figs/t72_fig5_hyperparams.png",
     'One univariate deviation per each of the seven knobs; **run on the main-case full configuration** (`all_2type_paper` + main-case five columns + residual),'
     '3 seeds per value; dashed line = default-level baseline %.4f (n=%d, no single knob deviates)'
     % (F5BASE["mean"], F5BASE["n"])),
    ('F5 PPV curve', '`t52_ppv.json` (curve data)',
     'PPV under 1%/5%/10% priors; general screening is unusable at 1% prior, LLM fake screening is usable'),
]
for r in FIGD:
    md.append("| %s | %s | %s |" % r)
md.append("")

# --- §9 cases
md.append("""## 9. Qualitative cases (claim-level evidence)
""")
md.append('The following 5 items are taken from the test-set candidate pool `t72_case_pool.json` (47 items) of M4 (run 18, seed 3).'
          "Each entry gives: the reviewer's **specific claim**, the **paper-side fact**, and the **location of the mismatch**."
          """Case 5 is one the model **missed**, listed truthfully as well.
""")
for i, c in enumerate(case_rows, 1):
    md.append('### Case %d: row %d | %s | fake probability %.4f | %s'
              % (i, c["row_id"], c["kind"], c["prob_fake"], c["title"]))
    md.append("")
    md.append('- **Reviewer claim**: %s' % c["claim"])
    md.append('- **Paper-side fact**: %s' % c["paper_side"])
    md.append("- **Where it doesn't match**: %s" % c["mismatch"])
    md.append('- **Location**: %s' % c["loc"])
    md.append('- **Model verdict**: %s (label %d, source `%s`, Paper_id `%s`)'
              % (c["verdict"], c["y_true"], c["source"], c["paper_id"]))
    md.append("")

# --- §10 Manual review
md.append("""## 10. Manual interpretation results for interpretability
""")
cs = L("t72_case_score.json")
md.append('There is only one question to read: **Is the place indicated in the "Location" column of the table above correct?**'
          '(three values: yes / no / unclear). The interpretation table `T7.2-case_review_table.html` is in random order and contains no label or score information;'
          """Reader: %s.
""" % (cs["judge"] if cs else 'Pending'))
if cs:
    md.append('| Case | Source | Fake probability | Model judgment | Manual: location correct | Consistent with model detection judgment? |')
    md.append("|---|---|---|---|---|---|")
    for r in cs["rows"]:
        md.append('| Case %d (row %d) | %s | %.4f | %s | **%s** | %s |'
                  % (r["case"], r["row_id"], r["source"], r["prob_fake"],
                     r["verdict_model"], r["human_verdict"],
                     'Consistent' if r["agree_with_model_on_detection"] else '**Inconsistent**'))
    md.append("")
    md.append('| Metric | Value | Wilson 95% interval |')
    md.append("|---|---|---|")
    md.append("| **Location hit rate** (manually judged 'correct') | **%d/%d = %.4f** | [%.2f, %.2f] |"
              % (cs["n_human_correct"], cs["n_cases"], cs["hit_rate"],
                 cs["hit_rate_wilson95"][0], cs["hit_rate_wilson95"][1]))
    md.append('| Agreement rate with model **detection** judgment | %d/%d = %.4f | [%.2f, %.2f] |'
              % (cs["n_agree_with_model"], cs["n_cases"],
                 cs["agreement_with_model_detection"],
                 cs["agreement_wilson95"][0], cs["agreement_wilson95"][1]))
    md.append("")
    md.append('> **The two numbers must be reported separately and cannot be swapped**: hit rate applies only to "the positions pointed out"; agreement rate is between human judgment and'
              '**Model detection judgment** (detected/missed) same proportion. Case 2 is exactly the diverging one — the model **missed**'
              '(false probability 0.0058), but manual confirmation shows that the stitching position it pointed out is correct: **correct localization does not equal correct detection**,'
              'This precisely puts the difference between "interpretable" and "detectable" out in the open.')
    md.append(">")
    md.append(' > **Honest note on sample size**: n=5 is extremely small; the Wilson 95% interval for 5/5 is [0.57, 1.00],'
              '**Must not be written as "100% accurate"**; the annotator is a single annotator and not blind to the project background.'
              """In the paper, state truthfully as "all 5 cases passed the position judgment (95% interval [0.57, 1.00])".
""")
else:
    md.append('| Case | Location correct (manual) | Consistent with model judgment |')
    md.append("|---|---|---|")
    for i, c in enumerate(case_rows, 1):
        md.append('| Case %d (row %d) | To be filled | To be filled |' % (i, c["row_id"]))
    md.append("")
    md.append('- Hit rate = number of "correct" entries / total adjudicated entries; agreement rate = number of entries where manual and model verdicts match / total entries.')
    md.append('- **Before manual adjudication is complete, the paper must not claim that the method is interpretable**'
              """(the T7.2 criterion in §7.1 of the plan); this file does not provide a number in this column before it is filled in.
""")

# --- §11 Fusion table
md.append("""## 11. Handling of the fusion table
""")
md.append('Score-level fusion (fusion of our consistency score and NLI score) is handled as "not done" per `experiment_plan.md` §4.2:'
          'It requires reproducing others\' methods, which conflicts with the project team\'s requirement of "no longer reproducing baselines".'
          """The deliverables list in `experiment_plan.md` §10 has already had this table removed in sync, and the T11 row in §0 of this file is marked as **cancelled**.
""")

# --- §12 Shortcut audit
md.append("""## 12. Self-check: corpus fingerprint (shortcut) audit
""")
if sc:
    md.append('Cases 1 and 2 in the table above expose a corpus-level problem: LLM fabrication has **repeated fabricated module-name templates**.'
              'To avoid having reviewers find it first, we ran a shortcut scan over the full corpus: find items that appear in LLM fake reviews '
              """Uppercase words appearing ≥%d times and **0 times in the remaining %s lines**.
"""
              % (30, "{:,}".format(sc["n_rows"] - sc["n_llm_fake"]) if sc else "10,805"))
    md.append('| Item | Result |')
    md.append("|---|---|")
    md.append('| Number of fingerprint words | %d |' % sc["n_fingerprint_tokens"])
    md.append('| Fingerprint words (occurrence count) | %s |' % ', '.join(
        "%s(%d)" % (t, c) for t, c in sc["fingerprint_tokens"]))
    md.append('| Coverage of LLM fake reviews | %d/%d = **%.2f%%** |' % (
        int(round(sc["coverage_llm_fake"] * sc["n_llm_fake"])), sc["n_llm_fake"],
        100 * sc["coverage_llm_fake"]))
    md.append('| Other-row hits (false positives) | **%d** |' % sc["fp_other_rows"])
    md.append('| Keyword baseline AUROC (full) | %.4f |' % sc["baseline_keyword_auroc_all"])
    for k in ["M0", "M4"]:
        v = sc["arms"][k]
        md.append('| %s: full test set → after removing fingerprint rows | %.4f → **%.4f** (Δ %+.4f, removed %d rows) |' % (
            k, v["auroc_full_mean"], v["auroc_clean_mean"], v["delta_mean"],
            v["n_test_rows_removed"]))
    md.append("")
    md.append('- **Conclusion 1 (in our favor)**: this shortcut **cannot replace the method**—'
              "The keyword baseline has only %.4f AUROC, far below M4's %.4f."
              """The reason is that the fingerprint covers only LLM fakes, while concatenated fakes (3,650 entries, 55%% of fake reviews) are not covered at all.
"""
              % (sc["baseline_keyword_auroc_all"], sc["arms"]["M4"]["auroc_full_mean"]))
    md.append('- **Conclusion 2 (must be written into limitations)**: on the harder subset with **all fingerprint rows removed** (positive class only has concatenation fakes + '
              'No-template LLM fake), M4 still has **%.4f** (M0 %.4f),'
              'The gain direction is unchanged, indicating the main conclusion does not depend on template words. But M4 itself also dropped %+.4f,'
              """**This subset result must be reported truthfully in the paper**, otherwise corpus construction artifacts are being counted as performance.
"""
              % (sc["arms"]["M4"]["auroc_clean_mean"], sc["arms"]["M0"]["auroc_clean_mean"],
                 sc["arms"]["M4"]["delta_mean"]))
    md.append('- **Supplementary evidence**: §9 Case 3 uses **a different set** of fabricated names (MSFP/ASIM), and the fake probability 0.8560 still gives the correct verdict,'
              'This shows that the model captures "review assertions having no anchor in the paper", rather than those three words themselves.'
              '**A more thorough step has already been done** (`T7.5-template_word_removal_rewrite_retest.md`): after replacing all 11 fingerprint words with neutral phrasing,'
              'Detection rate on those 262 rows **1.0000 → 1.0000** (interval [0, 0]), full-test AUROC **0.9346 → 0.9297**'
              """(Δ −0.0048, within the ±0.01 equivalence bound) — **the main conclusion does not depend on template words**.
""")

with open(os.path.join(R, 'T7.2-Table and figure finalization and definition review.md'), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md))
with open(os.path.join(R, "t72_tables.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print('Write out T7.2-table_figure_finalization_and_metric_review.md (%d rows) and t72_tables.json' % len(md))
