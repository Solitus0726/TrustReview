# T7.3 version consistency record and symbol revision list: map each assertion in the original paper to our config and new numbers.
# Paper original-text positions come from results/t73_paper_lines.json (extracted by extract_paper_lines.py from the submitted PDF,
# Line numbers are the left-margin line numbers of that version). All paper text rewriting is the project team's responsibility; this file only produces the check table and recommended actions.
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\make_t73.py"

import json
import os

R = os.path.join("Full Experiments", "results")


def L(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        print('!! Missing', p)
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


lines = L("t73_paper_lines.json") or {}
rd = L("t36_redraw.json") or {}
dn = L("d_nores_stats.json") or {}
mt = L("t21_main_table.json") or {}
args = L("t73_run18_args.json") or {}
t3 = (rd.get("table3_relation_ablation") or {}).get("arms", {})


def q(n):
    # Get the original text for a row number (may be two-column; take the first)
    for e in lines.get(str(n), []):
        return e["text"]
    return None


def f4(x):
    return "%.4f" % x


md = []
out = {}
md.append("""# T7.3 assertion check and symbol revision list (for the project team)
""")
md.append('**This file does not change the paper text**; it only lays out clearly "paper original assertion → corresponding configuration → new numbers → recommended action".'
          'Line numbers for the original text positions are taken from the margin line numbers of the submission-version PDF (extraction artifact `t73_paper_lines.json`,'
          """script `extract_paper_lines.py`), when citing please use both page + line number for location.
""")

# --- §1 Assertion checks
md.append("""## 1. Assertion check table
""")
A = [
    dict(no="A1", kind='**Must fix**',
         text="“Extensive experiments demonstrate that TrustReview can effectively identify fake peer "
              "reviews that evade style-based detectors, **outperforming baseline methods and advanced LLMs**.”",
         loc='Abstract, L43–L45 (p1 left column)',
         cfg='The main table uses the **paper grouping 70/15/15** split; the baselines in paper Table 2 use a **row-level split**, and the LLM/NLI two rows only appear in early reply materials',
         new='We have not done same-split comparisons with any baseline (project team decision: baselines are not reproduced or rerun), so there is **no support for "exceeding LLM"'
             'Evidence for this comparison**; in the early response materials, GLM4.7 89.95/89.98/89.89, DeBERTa-NLI 90.56/90.59/96.14 '
             "All **higher than** TrustReview's 80.39/80.39/87.38 in Table 2 of the paper",
         suggest='Delete "outperforming ... advanced LLMs"; if a comparison is to be kept, it can only be written as "under **different partitioning criteria**, compared with Table 2 of the paper'
                 'Baseline tied", and truthfully state that the sources of the LLM/NLI two rows are early reply materials'),
    dict(no="A2", kind='**Must fix**',
         text="“We propose a consistency-aware detector …, which jointly models semantic alignment between "
              "papers and reviews, and **structural interactions among reviewers, reviews, and papers**.”",
         loc='Contribution point 2, L150–L157 (p2 right column)',
         cfg='The main protocol is the **merged two-type node graph** (paper/review) + `--residual true` (`run_args.json`: '
             '`dataset=all_2type_paper`, `residual=true`); reviewer nodes in the data are **in one-to-one correspondence with reviews**'
             '(13,747 reviews correspond to 13,747 mutually distinct reviewers)',
         new='reviewer node is a deterministic duplicate and **carries no cross-paper behavior signal**; in the three-class graph, all three relations in the relation ablation fall within ±0.01 '
             'Within the equivalence bound (see A8), indicating that "structural interaction" is not the source of performance. What truly brings gains is **the consistency score as a review node feature**'
             '(M4 vs M0: Δ AUROC +0.1176, 95% CI [+0.1041, +0.1321], superior)',
         suggest='Rewrite the contribution as "inject the content consistency score as a reviewer node feature into the heterogeneous graph", and delete or weaken the behavioral modeling of reviewers;'
                 'if the three-type node graph is retained, must note that the main results are on the two-type graph basis, and that reviewer nodes are deterministically derived'),
    dict(no="A3", kind='**Must fix**',
         text="“To the best of our knowledge, **it is the first dataset** that explicitly supports paper-review "
              "consistency learning for detecting fake peer reviews.”",
         loc='Contribution point 3, L158–L163 (p2 right column)',
         cfg='Our corpus = PeerRead original reviews 6,359 + cross-paper concatenation 3,650 + LLM real 796 + LLM fake 2,942',
         new='See the dataset comparison table in §4: public datasets/works already exist with **paper-review content consistency** as the core motivation'
             "(CoCoNUTS etc.), the claim 'first' risks being directly refuted",
         suggest='Change the scope per the conclusion in §4 (e.g., to "the first to **simultaneously** include human spliced fabrication and LLM fabrication, with claim-level consistency'
                 'feature evaluation set"), stop using the infinite "first dataset"'),
    dict(no="A4", kind='**Must fix**',
         text="“…training set, validation set, and test set ratio of **7:2:1**, respectively.”",
         loc='experimental setup, L712 (p7 left column)',
         cfg='The main protocol for this round is **grouped by paper 70/15/15** (2,027/434/435 papers; 9,629/2,051/2,067 rows);'
             'Also ran two sensitivity settings, 60/20/20 and 80/10/10',
         new='70/15/15: AUROC 0.9333±0.0027;60/20/20: 0.9298±0.0016;80/10/10: 0.9315±0.0034——'
             'Three levels, range 0.0035, **all within the ±0.01 equivalence bound, training set ratio is not sensitive**',
         suggest='Change 7:2:1 to **70/15/15 grouped by paper**, and add a sentence on the three-tier sensitivity conclusion;'
                 'Also explain why the split level was changed from row-level to paper-level (to avoid leakage within the same paper, see A6)'),
    dict(no="A5", kind='**Must fix**',
         text="“Nevertheless, TrustReview consistently maintains an F1-score above 0.75, demonstrating the "
              "stability of the proposed framework and highlighting its potential to effectively **learn spurious "
              "features** under limited sample conditions.”",
         loc='Figure 5 conclusion sentence, L824–L830 (p8)',
         cfg='Measured three levels of train set ratio (M4, 3 seeds/level)',
         new='F1 measured about 0.85 (Acc 0.85 tier); the paper\'s "always above 0.75" **does not conflict with the measurement**; but "learn spurious features"'
             'It is a **self-harming statement**—it amounts to admitting the model learned spurious correlation',
         suggest='Keep the robustness conclusion "F1 above 0.75" and replace with measured values; **delete learn spurious features**,'
                 'Change to "performance drops when training samples are limited but remains within a usable range"'),
    dict(no="A6", kind='**Must fix**',
         text="“TrustReview  80.39  80.39  87.38”",
         loc="Table 2's TrustReview row, L714 (p7)",
         cfg="This row of the paper = full set + **row-level split** + three node types original configuration, and is the **maximum** of 7 repeats of the same configuration in the senior's 40-run archive"
             '(single run, no significance)',
         new='The same group in the main table for this round is **mean±std over 10 seeds**: Acc 0.8619±0.0042 / AUROC 0.9346±0.0024 (M4)',
         suggest="Table 2's TrustReview row changed to **mean±std over multiple repeats**, and the table note states the number of seeds and the split basis;"
                 'Do not use "highest among repeats" again'),
    dict(no="A7", kind='**Must fix**',
         text='The Real Reviews column of the AI-led Reviews row says **0**, and the whole-table total is **12,951**',
         loc='Table 1, p6',
         cfg='CSV (13,747 rows) row-by-row statistics',
         new='AI-led (`source=LLM`) actual counts = **796 real / 2,942 fake / 3,738 total**; the whole table should be '
             '**7,155 true / 6,592 fake / 13,747 total** (difference of 796 entries)',
         suggest='Replace with the updated Table 1 in T7.2 §2; change all places in the paper body citing 12,951 to 13,747 as well'),
    dict(no="A8", kind='**Must fix (conclusion direction is opposite)**',
         text='Table 3 "Ablation of Each Relation": w/o ewrite 77.87, w/o eabout 78.28, '
              '**w/o ereview 75.93** (full 80.39); the main text says removing ereview causes the largest drop',
         loc='Table 3 and conclusion sentence, L823–L825, L833, L839 (p7–p8)',
         cfg='Three-type graphs (`all_3type_paper`), we have residual base 3 seeds/cell, paper original config (no residual) base 3 seeds/cell;'
             'differences are same-seed paired',
         new='**With residual base** Macro-F1: full 0.7185 → w/o e_write 0.7130 (−0.0055), w/o e_about 0.7047'
             '(−0.0138), **w/o e_review 0.7235 (+0.0050, actually higher)**.'
             '**No residual base** (original paper configuration) AUROC paired difference: w/o e_write −0.0037 [−0.0115, +0.0038],'
             'w/o e_about −0.0094 [−0.0165,  −0.0020], w/o e_review **+0.0018** [−0.0053,  +0.0094]——'
             '**All three relations fall within the ±0.01 equivalence bound or cross it; none causes the largest drop**',
         suggest='The causal conclusion of Paper Table 3 **did not replicate** and must be changed: write "the ablations of all three relations are within the equivalence bound,'
                 'This shows that the relation type carries no measurable signal", and states that e_review is a deterministically derived edge (reviewer and review correspond one-to-one),'
                 'It should not carry behavioral signals in the first place; also withdraw statements such as "relational ablation proves structural interaction is effective"'),
    dict(no="A9", kind='Suggested change',
         text="“we can also update the review embedding H𝑟2𝑝 to capture the latent **behavioral characteristics "
              "of the reviewer** who wrote this review through the Eq. (6)”",
         loc='§4.2.2, L485–L487 (p5 right column)',
         cfg='reviewer corresponds one-to-one with review (no cross-paper review behavior)',
         new='This channel cannot capture reviewer behavioral differences; empirically, removing e_review does not affect performance (A8)',
         suggest='Remove the wording "behavioral characteristics", or change it to "structural attribution relationship"'),
    dict(no="A10", kind='Record (do not modify text)',
         text='Table 2 nine-row baseline numbers (SBERT 74.15 / FAME 64.07 / DMGI 66.97 / GCN 70.58 / GAT 73.44 / '
              'BPHGNN 50.90 / MECCH 79.79 / DCMGNN 52.24)',
         loc='Table 2, around L700 (p7)',
         cfg="Project team decision: the baseline is **not reproduced and not rerun**; the paper's numbers are carried over as-is",
         new='No new numbers; for comparability see T7.2 §7: the paper baseline is a **row-level split**, a different convention from our paper-grouped split',
         suggest='Keep the original numbers, but state in the table note "baseline numbers follow the original paper\'s protocol (row-level split), which differs from the main table protocol of this paper; for reference only";'
                 "Also: GCN/GAT's Acc and AUC are inconsistent (70.58/63.63), BPHGNN and DCMGNN are at random level,"
                 'The project team decides whether to explain these two places in the main text'),
    dict(no="A11", kind='Needs to be synced',
         text="“there are **three types of nodes**, containing 𝑃𝑎𝑝𝑒𝑟, 𝑅𝑒𝑣𝑖𝑒𝑤𝑒𝑟, and 𝑅𝑒𝑣𝑖𝑒𝑤… "
              "V = V𝑝 ∪ V𝑟 ∪ V𝐼”",
         loc='§4.1, L383–L385(p4)',
         cfg='The main protocol is the **two-type node graph** (paper/review) + residual',
         new='Three-type graphs degenerate into a constant predictor under all four settings, must use `--residual true`; two-type graphs + residual is the carrier graph',
         suggest='Confirmed with the project team the structural setting of the method section: the main result is the two-type graph, and the three-type graph is an ablation/appendix;'
                 'if the main text still says three types of nodes, the experimental section must clarify which graph the main table uses'),
]
for a in A:
    md.append("""### %s | %s
""" % (a["no"], a["kind"]))
    md.append('- **Original paper text**: %s' % a["text"])
    md.append('- **Location**: %s' % a["loc"])
    md.append('- **Corresponding configuration**: %s' % a["cfg"])
    md.append('- **New numbers / facts**: %s' % a["new"])
    md.append("""- **Recommended action**: %s
""" % a["suggest"])
out["assertions"] = A

# --- §2 Symbol list
md.append("""## 2. List of formula and notation revisions (eight items from archived v2 §10 + §4.2.2 rewrite)
""")
md.append('implementation status three tiers: **finalized** (the required wording has been given this round) | **to project team** (paper text needs changing, location given) |'
          """**Cannot verify** (this wording cannot be found in the submission-version PDF; source to be confirmed).
""")
md.append('| # | Issue | Paper location (line number) | Current state of the paper | Should be written as | Status |')
md.append("|---|---|---|---|---|---|")
SYM = [
    (1, 'Eq.(5) uses `e_write` to refer to "the paper\'s reviewer neighbors"', 'L479–L484 (p5 right column)',
     '`H_I2p = MeanMP(H_I, e_write)`, `N(v_p)` is called "the reviewer neighbors of the target paper node"',
     "The paper's reviewer neighbors should go through `e_review`; `e_write` is the reviewer→review edge."
     'Per the actually executed merged graph, this channel only has reviewer neighbors, so it is better written directly as reviewer-side aggregation', 'Hand over to the project team'),
    (2, 'Eq.(6) writes `N(v_r)` as "the target paper\'s reviewer neighbors"', 'L485–L493 (p5 right column)',
     '`H_r2p = MeanMP(H_p, e_review)`, yet it says "`N(v_r)` represents the reviewer neighbors of the target paper `v_p`"',
     '`v_r` refers to the **review** node throughout the paper (the `V_r` at L385); the semantics here are confused: it should be unified as "`N(v_r)` is the review `v_r`'
     'paper neighbors", or record the reviewer as `v_I`', 'Hand over to the project team'),
    (3, 'The attention weights `α` in Eq.(7)(8) have no learnable parameters', 'L502–L508 (p5 right column)',
     '`α_t = exp(H_t) / Σ exp(H_t_i)`, directly take exp of the **representation matrix** and then normalize',
     'Missing scoring function (projection/query vector). Either add learnable parameterization (e.g. `α_t = softmax(LeakyReLU(a^T[W H_t ‖ W H_r]))`),'
     'Either state honestly that this is a **fixed semantic-level weighting** rather than learnable attention', 'Hand over to the project team'),
    (4, 'Same symbol inconsistent in two places: `H_p2r` vs `H_I2p`', 'L478 (`H_p2r`) and Eq.(5) (`H_I2p`), Eq.(7) (`{p2r, I2r}`)',
     "The body text uses `H_p2r`, Eq.(5) defines `H_I2p`, Eq.(7)'s fusion set again uses `{self, p2r, I2r}`, and Eq.(6) is called `H_r2p`",
     'The four names refer to two things. Suggest unifying as `H_{p→r}` (paper to review) and `H_{I→r}` (reviewer to review),'
     'and use the same notation in the set of Eq.(7)', 'Hand over to the project team'),
    (5, 'layer-count convention: early reply materials said "single layer", the archive is `n_layers 2`', 'The paper body **has no** statement of the number of layers; the main-definition archive is in `run_args.json`',
     '— (not stated in paper)', 'Write per actual measurement: main config `n_layers = 2` (`t73_run18_args.json`);'
     'if the main text mentions the number of layers, write 2 layers and note the basis', 'Finalized (numbers verified)'),
    (6, 'consistency of one-hot features with Eq.(4)', 'L479–L480 and Eq.(4) (L495)',
     'The main text states that the reviewer uses one-hot as the initial features, and Eq.(4) applies a learnable transformation `ReLU(W_I·I)+B` to them',
     'Aligned with the actual practice of the main-protocol merged graph: the main protocol has **no** independent reviewer node; Eq.(4) is retained only as an appendix for the three-type graph;'
     'if retained, need to explain that one-hot is no longer one-hot after a learnable transformation', 'Hand over to the project team'),
    (7, 'Attention is described as "softmax over transformed representations" while Eq.(7)(8) has no parameterized transformation',
     'L498–L501 (p5 right column)', 'The main text says "attention-based mechanism / type-level attention",'
     'But there is no transformation matrix at all in Eq.(7)(8)', 'Either add a parameterized formula, or downgrade the wording to "type-level weighted fusion"', 'Hand over to the project team'),
    (8, 'In `ŷ`\'s "two logits through sigmoid (or softmax)", the "or" was left in', 'The wording was **not detected** in the paper PDF;'
     'The paper only says "Each of `ŷ` contains two logits that correspond to the real and fake categories" (L596, p6)',
     "—", 'If changing it, change it to one and explain: binary classification uses softmax to output two-class probabilities (this implementation uses `argmax` to read two columns of logits,'
     'Threshold version takes the false-class probability)', 'Cannot be verified (source suspected to be in early reply materials)'),
    (9, 'The inference-direction description is opposite to the implementation', 'After L596 (p6): `ŷ_i < τ` judged false',
     'Paper writes `ŷ_i < τ` to judge fake', 'This implementation is **fake if fake probability ≥ τ** (higher score means more fake).'
     'The two places point in opposite directions and must be unified; it is recommended to change the main text to "fake-class probability ≥ τ" and state that τ is selected on the validation set', 'Hand over to the project team'),
    (10, 'rewrite of §4.2.2 after node merging', '§4.2.2, L476–L520 (p5 right column)',
     'This section describes message passing in terms of **three node types** (including reviewer and Eq.(4))',
     'Rewrite per actual execution as the merged two types of graphs: reviewer no longer has its own node, the `e_write` channel disappears,'
     'Keep `self` (original review text) among the three sources `self / p2r / I2r`, and the review-paper alignment source;'
     'and state how `--residual true` and the consistency score are injected as **node features**', 'Hand over to the project team'),
]
for r in SYM:
    md.append("| %d | %s | %s | %s | %s | %s |" % r)
out["symbols"] = SYM

# --- §3 §4.2.2 key points
md.append("""
## 3. Key points for rewriting §4.2.2 (for the project team to write directly)
""")
md.append('1. **Graph construction**: nodes = two types, papers + reviews; edges = review→paper (`e_about`).'
          'reviewer is no longer built as a separate node (in the original three-class graph it corresponds one-to-one with review and is a deterministic duplicate);'
          'The two channels `e_write` / `e_review` disappear accordingly.')
md.append('2. **Must state the residual**: without `--residual true`, both graph types degenerate to constant predictors under all four settings;'
          'The residual connection is the prerequisite for the graph to be trainable (Group D of P3).')
md.append('3. **How the consistency score is injected**: concatenated into node features as an **input feature of the review node** (not an edge weight),'
          'Column name is `%s` (`feat_all.npz`). The injection column for the main protocol M4 is `%s`.'
          % (args.get("edge_feature", "data/arm_weights/feat_all.npz"),
             args.get("edge_feature_cols", "—")))
md.append('4. **All edge-weight experiments are negative results**: fixed weights, scaling up to equal magnitude, and letting the model learn attention are all within noise;'
          'What is effective is the feature pathway. This point should be stated explicitly in the method or experiments; it is precisely what shifts the contribution from "structural interaction" to "consistency features".')
md.append('5. **Hyperparameters**: `batch_size %s`, `hidden_dim %s`, `lr %s`, `dropout %s`, `n_layers %s`,'
          """`n_heads %s`, `max_mp_length %s`, `weight_decay %s`, `patience %s`, `n_epochs %s`(`run_args.json`). 
"""
          % (args.get("batch_size"), args.get("hidden_dim"), args.get("lr"), args.get("dropout"),
             args.get("n_layers"), args.get("n_heads"), args.get("max_mp_length"),
             args.get("weight_decay"), args.get("patience"), args.get("n_epochs")))

# --- §4 Dataset comparison
ds = L("t73_dataset_compare.json")
md.append("""## 4. Dataset comparison table material
""")
if ds:
    md.append('| Dataset | Year/source | Scale | Uses paper body content | Supports consistency learning | Relation to this paper |')
    md.append("|---|---|---|---|---|---|")
    for r in ds["rows"]:
        md.append("| %s | %s | %s | %s | %s | %s |" % (
            r["name"], r["year"], r["scale"], r["uses_paper_content"],
            r["consistency"], r["relation"]))
    md.append("\n%s\n" % ds["impact"])
    out["dataset_compare"] = ds
else:
    md.append("""(filled from `t73_dataset_compare.json`; not yet ready when this file was generated.)
""")

# --- §5 R4-3/R4-7
md.append("""## 5. R4-3 / R4-7 corresponding entries verifiable
""")
md.append('| Reviewer comment | Requirement | Location in this document | Verifiable status |')
md.append("|---|---|---|---|")
md.append('| R4-3 Formula and symbol ambiguity | Rewrite §4.2.2 using the channel mechanism; implement the v2 §10 checklist item by item | '
          'The 10 items in §2 (including Eq.(5) `e_write`, Eq.(6) `N(v_r)`, Eq.(7)(8) no learnable parameters, `ŷ` definition) + §3 rewrite key points | '
          '**Each item has a status**: 6 "submitted to project team", 1 "finalized", 1 "cannot verify", 2 need syncing |')
md.append('| R4-7 Clarify Eq.(5)/attention/layer count/one-hot/`ŷ` | Same as above, rewrite layer count per actual measurements | '
          'Items 1, 3, 5, 6, 7, 8 of §2 | Number of layers finalized as `n_layers 2` per `run_args.json`;'
          'the rest give the expected wording; rewriting is left to the project team |')
md.append("")

with open(os.path.join(R, 'T7.3-Assertion check and sign revision list.md'), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md))
with open(os.path.join(R, "t73_assertions.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print('Write out T7.3-assertion_check_and_symbol_revision_list.md (%d rows) and t73_assertions.json' % len(md))
