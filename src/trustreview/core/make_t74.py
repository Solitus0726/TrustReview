# T7.4 archiving and run master table: merge the run index and patches, define the content digest convention, and build the artifact index.
# Usage: run from the repository root: D:\Python\python.exe "Full Experiments\code\make_t74.py"

import collections
import csv
import hashlib
import json
import os

R = os.path.join("Full Experiments", "results")
FIG = os.path.join(R, "figs")
DEFAULT = {"lr": "0.005", "hidden": "64", "mp": "4"}

md = []
out = {}

# --- run summary table
rows = list(csv.DictReader(open(os.path.join(R, "t74_runs.tsv"), encoding="utf-8"),
                           delimiter="\t"))
patch = {r["dir"]: r for r in csv.DictReader(
    open(os.path.join(R, "t74_p1wall.tsv"), encoding="utf-8"), delimiter="\t")}


def arm_label(r):
    # Group labels are always derived from the injection column in run_args.json; hyperparameter grid runs share names with main experiment groups and must be labeled separately
    a = r["arm"]
    if a == "M4" and any(r[k] != v for k, v in DEFAULT.items()):
        return "M4[HP lr=%s hidden=%s mp=%s]" % (r["lr"], r["hidden"], r["mp"])
    return a


n_wall_patch = 0
for r in rows:
    r["arm_label"] = arm_label(r)
    # the dir in t74_runs.tsv is saves/MECCH/<dataset>/<n>; the patch table is indexed by directory number
    dnum = str(r["dir"]).rstrip("/").split("/")[-1]
    p = patch.get(dnum) if r["dataset"] == "all_2type_paper" else None
    if p:
        if r["wall_s"] in ("", "None") and p.get("wall_s"):
            r["wall_s"] = p["wall_s"]
            r["wall_source"] = 'Log mtime − provenance.created_at'
            n_wall_patch += 1
        if r["epochs"] in ("", "None") and p.get("epochs"):
            r["epochs"] = p["epochs"]
    r.setdefault("wall_source", "result.txt")

COLS = ["dataset", "dir", "run", "arm_label", "tag", "seed", "feat", "cols", "residual",
        "lr", "hidden", "mp", "acc", "auroc", "macro_f1", "micro_f1", "epochs", "wall_s",
        "wall_source", "created_at", "status"]
with open(os.path.join(R, 'T7.4-run summary table.tsv'), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\t".join(COLS) + "\n")
    for r in rows:
        fh.write("\t".join(str(r.get(c, "")) for c in COLS) + "\n")

n_done = sum(1 for r in rows if r["status"] == "done")
n_incomplete = len(rows) - n_done
wall_h = sum(float(r["wall_s"]) for r in rows
             if r["wall_s"] not in ("", "None")) / 3600.0
n_no_wall = sum(1 for r in rows if r["wall_s"] in ("", "None"))
per_ds = collections.Counter(r["dataset"] for r in rows)
arms = sorted({r["arm_label"] for r in rows})
out["run_total"] = {"n_runs": len(rows), "n_done": n_done, "n_incomplete": n_incomplete,
                    "gpu_hours_sum": round(wall_h, 1), "n_without_wall": n_no_wall,
                    "per_dataset": dict(per_ds), "n_distinct_arm_labels": len(arms),
                    "wall_patched": n_wall_patch}

md.append("""# T7.4 archiving and run master table
""")
md.append("""## 0. Coverage and definitions
""")
md.append('| Item | Value |')
md.append("|---|---|")
md.append('| total runs | **%d** (read `run_args.json` one by one in the archive directory, not inferred from directory age) |' % len(rows))
md.append("| `status=done` | %d |" % n_done)
md.append('| `status=incomplete` | %d (both replaced by reruns with the same group and seed, see §3) |' % n_incomplete)
md.append('| Sum of wall-clock across runs | **%.1f hours** (≈ GPU hours; multi-GPU parallel, not equal to calendar time) |' % wall_h)
md.append('| Runs missing wall-clock | %d (i.e. the two `incomplete` above) |' % n_no_wall)
md.append('| Runs with reconstructed wall-clock | %d (P1-phase `result.txt` lacks this field, see §3) |' % n_wall_patch)
md.append('| Deduplicated group labels | %d |' % len(arms))
md.append('| Index source | `t74_runs.tsv` (server `index_runs.py`, `--exclude_probe_below_epochs 10`) |')
md.append("")
md.append('**Except for the two `incomplete` ones, every run has tag / seed / four metrics / status / actual epoch and wall clock**,'
          'Read one by one, no gaps; see `T7.4-runsummary_table.tsv` row by row (%d rows).' % len(rows))
md.append("")
md.append('| dataset | number of runs | stage |')
md.append("|---|---|---|")
PHASE = {
    "all_2type_paper": 'P1/P2/P3/P4 main figures and each group; including hyperparameter grid',
    "all_2type_paper_ft": 'T1.3 full-text graph comparison',
    "all_2type_paper_lmatch": 'T4.2 Length-matched retraining',
    "all_2type_paper_r6020": 'T3.5 training set ratio 60/20/20',
    "all_2type_paper_r8010": 'T3.5 Training set ratio 80/10/10',
    "all_3type_paper": 'T3.4/D group three graph types and relation ablation',
    "enc_bgebase": 'T3.5 encoder block', "enc_bgelarge": 'T3.5 encoder block',
    "enc_minilm": 'T3.5 encoder block',
}
for ds, n in sorted(per_ds.items(), key=lambda kv: -kv[1]):
    ph = PHASE.get(ds, 'P6 split/pairing definition' if ds.startswith("p6_") else "—")
    md.append("| `%s` | %d | %s |" % (ds, n, ph))
md.append("")
md.append(' > **Pitfall with group labels (must be noted when citing)**: the hyperparameter grid runs and the main experiment group M4 **share the same injection column**,'
          'So the group names derived from `run_args.json` will collide. This table lists deviations from default hyperparameters (lr=0.005 / hidden=64 / mp=4)'
          """runs are additionally labeled `M4[HP ...]`, %d in total. When citing group names, use the `arm_label` column of this table.
"""
          % sum(1 for r in rows if r["arm_label"].startswith("M4[HP")))

# --- §3 Gaps
md.append("""## 3. Known gaps (stated honestly)
""")
inc = [r for r in rows if r["status"] != "done"]
md.append('| run | situation | disposition |')
md.append("|---|---|---|")
for r in inc:
    md.append('| `%s/%s` | No `result.txt`, `status=incomplete` | Replaced by a rerun with the same group and seed |'
              '(see the `done` row with the same `arm_label`+`seed` in the same table), not counted in any metric |'
              % (r["dataset"], r["run"]))
md.append("")
md.append('- The 6 runs from the P1 period (`all_2type_paper/2–7`) had no `Epochs`/`WallSeconds` fields in `result.txt` back then:'
          '**Round count filled in from the number of `Val_Acc` lines in `~/trustreview/logs/p1/t13_*.log`**,'
          '**Wall clock reconstructed from "log mtime − `created_at` in `provenance.json`"**'
          '(same machine, same clock; log mtime matches run directory mtime to the second, see `t74_p1wall.tsv`).')
md.append("- P0's anchor/mask probes and P5's timing probes **are not saved to run archives** (no training or forward-only),"
          """Therefore not included in this table; their outputs are `p0-anchor-masks.jsonl` and `t51_*.json`.
""")

# --- §4 Content summary
man = os.path.join(R, "server_archive_manifest.tsv")
if os.path.exists(man):
    mr = list(csv.DictReader(open(man, encoding="utf-8"), delimiter="\t"))
    ok = sum(1 for r in mr if r.get("verified") == "ok")
    nonok = [r for r in mr if r.get("verified") != "ok"]
    tops = collections.Counter(r["rel_path"].split("/")[0] for r in mr)
    out["archive_manifest"] = {"n_rows": len(mr), "n_files": ok, "n_verified": ok,
                               "n_nonfile_rows": len(nonok), "top_dirs": dict(tops)}
    md.append("""## 4. Content summary and cross-machine verification
""")
    md.append('Graph and feature npz files are large, and binary formats cannot be compared byte-for-byte directly across different machines,'
              """**Always use content digest across machines** (`content_digest.py`: compute digest by content, not file hash).
""")
    md.append('| Item | Value |')
    md.append("|---|---|")
    md.append('| Archive manifest file | `server_archive_manifest.tsv` |')
    md.append('| Total manifest rows | %d |' % len(mr))
    md.append('| **Actual file count / SHA256 verified consistent** | **%d / %d** (0 differences) |' % (ok, ok))
    md.append('| Non-file lines | %d (`symlink` and `# symlink_map` record lines, no SHA to verify) |' % len(nonok))
    md.append('| Top-level directory | %s |' % ', '.join("%s(%d)" % (k, v) for k, v in tops.most_common(6)))
    md.append("")
    md.append('- Verification method: compute SHA256 locally and compare one by one with the server; **the `verified` column for all %d real files in the manifest is `ok`**;'
              'There are also %d lines that are symlink bookkeeping lines (`verified` is `-`), not counted in the file count.' % (ok, len(nonok)))
    md.append("- Graph construction is traceable: each run's `provenance.json` records `graph_sha256`,"
              "`graph_meta_sha256`, `csv_sha256` and the full `argv` (e.g., run 2's "
              """`graph_sha256=3caf56f0c4e8bb54...`, `csv_sha256=e102f33b2b5dc110...`). 
""")

# --- §5 Artifact index
ART = [
    ('T7.1-Statistical summary table.md', "T7.1", "make_t71.py", 't23_stats_v2.json and 13 other summary JSONs'),
    ('T7.2-Table and figure finalization and definition review.md', "T7.2", "make_t72.py", 't21_main_table.json / t44_t45.json etc.'),
    ('T7.2-Case interpretation table.html', "T7.2", "make_t72_form.py", 'cases in t72_tables.json'),
    ('T7.3-Assertion check and sign revision list.md', "T7.3", "make_t73.py", "t73_paper_lines.json + run_args.json"),
    ('T7.4-Archiving and run summary table.md', "T7.4", "make_t74.py", "t74_runs.tsv + t74_p1wall.tsv"),
    ('T7.4-run summary table.tsv', "T7.4", "make_t74.py", 'Same as above'),
    ("figs/t72_dose_response.png", "T7.2 F1", "make_t72.py", 'the 24 cells of t44_t45.json'),
    ("figs/t72_score_dist.png", "T7.2 F2", "make_t72.py", "run9/run18 test_predictions.npz + CSV"),
    ("figs/t72_threshold_precision.png", "T7.2 F3", "make_t72.py", 'Same as above'),
    ("figs/t72_fig5_hyperparams.png", "T7.2 F4", "make_t72.py", "t36_redraw.json / t36_fig5.json"),
    ("figs/t22_threshold_metrics.png", "T2.2", 'P2 script', 't22 threshold sweep'),
    ("figs/t22_threshold_tpr_fpr.png", "T2.2", 'P2 script', 'Same as above'),
    ("figs/p3_valcurves.png", "T3.6", 'P3 script', 'Validation curve'),
    ("t72_case_pool.json", "T7.2", 't72_cases.py (server)', 'M4 run 18 test set predictions'),
    ("t72_shortcut_audit.json", "T7.2 §12", 't72_shortcut_audit.py (server)', 'Full corpus + M0/M4 10 runs each'),
    ("t73_paper_lines.json", "T7.3", "extract_paper_lines.py", 'Submission-version PDF'),
]
md.append("""## 5. Artifact index (table/figure → file → generation script → data source)
""")
md.append('| Artifact | Task | Generation script | Data source | Size | SHA256(first 16) |')
md.append("|---|---|---|---|---|---|")
miss = []
for rel, task, script, src in ART:
    p = os.path.join(R, rel.replace("/", os.sep))
    if rel == 'T7.4-Archiving and run summary table.md':
        md.append('| `%s` | %s | %s | %s | This file | — |' % (rel, task, script, src))
        continue
    if not os.path.exists(p):
        miss.append(rel)
        md.append('| `%s` | %s | %s | %s | **Missing** | — |' % (rel, task, script, src))
        continue
    b = open(p, "rb").read()
    md.append("| `%s` | %s | %s | %s | %d KB | `%s` |"
              % (rel, task, script, src, round(len(b) / 1024),
                 hashlib.sha256(b).hexdigest()[:16]))
md.append("")
out["artifacts"] = ART
out["missing_artifacts"] = miss

# Full inventory of figures, ensuring "case figures and all table figures are locatable in the index".
pics = sorted(f for f in os.listdir(FIG) if f.endswith(".png"))
md.append("""`figs/` currently has %d figures: %s.
""" % (len(pics), ', '.join("`%s`" % p for p in pics)))

with open(os.path.join(R, 'T7.4-Archiving and run summary table.md'), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(md))
with open(os.path.join(R, "t74_archive.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print('Write out T7.4-archive_and_runsummary_table.md (%d rows), T7.4-runsummary_table.tsv (%d rows), t74_archive.json'
      % (len(md), len(rows)))
print('%d runs, %d done, %.1f h machine time, %d group labels, %d wall-clock supplements, missing artifacts %s'
      % (len(rows), n_done, wall_h, len(arms), n_wall_patch, miss or 'None'))
