# Generate the run summary table from the run directories themselves (do not infer from directory age, to avoid mix-ups under concurrency):
# Per run, read run_args.json (seed / injection column / residual / patience) and result.txt (four metrics + actual epochs and wall clock),
# provenance.json (command line, git commit, creation time), and give the arm label.
# Optional --log_pattern to recover actual epoch counts from logs (P1 runs were run before epoch counts were added to result.txt).
# Usage (server, working dir ~/trustreview/proj):
#   python index_runs.py --datasets all_2type_paper,all_2type_paper_ft \
#       --out ~/trustreview/results/run_index.tsv --log_dir ~/trustreview/logs/p1 \
#       --log_pattern "t13_{ds}_{arm}_s{seed}.log"

import argparse
import glob
import json
import os

COLS = ["Acc", "AUROC", "Macro-F1", "Micro-F1", "BinF1", "Epochs", "WallSeconds"]


def read_result(path):
    out = {}
    if not os.path.exists(path):
        return None
    for line in open(path, encoding="utf-8"):
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


# Arm labels: map "injection file + column combination" to the arm names in plan §5.1; unrecognized ones are written as C:<file>|<col>
ARM_MAP = {
    ("none", ""): "M0",
    ("feat_all.npz", "z"): "M1",
    ("feat_all.npz", "gap,halfsim"): "M2",
    ("feat_all.npz", "z,gap,halfsim"): "M3",
    ("feat_all.npz", "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"): "M4",
    ("feat_sem_all.npz", "z,sem_gap"): "M5",
    ("feat_all.npz", "z,lenz"): "M6",
    ("feat_all_rand.npz", "z"): "M7",
}


def arm_label(ef, cols):
    ef_name = "none" if ef in (None, "none", "") else os.path.basename(str(ef))
    key = (ef_name, cols or ("" if ef_name == "none" else "z"))
    if key in ARM_MAP:
        return ARM_MAP[key]
    return "C:%s|%s" % (ef_name, key[1])


# Non-primary variants: merge dataset, residual, ablation switch and model into the label,
# Otherwise "three graph types + no residual" and "three graph types relation ablation" would be labeled M0 like the main definition (this is the trap in P3 groups C/D).
DS_TAG = {"all_2type_paper": "2t", "all_3type_paper": "3t", "all_2type_paper_ft": "2tft",
          "all_2type_paper_fitall": "2tfitall", "myreviews": "myrev"}
ABL = ("no_text", "no_ewrite", "no_eabout", "no_ereview")


def variant_label(a, dataset, base):
    # Label = base arm name + all "non-primary" markers (dataset / no residual / ablation switch / model / custom edge weight).
    # Under the main rule (all_2type_paper, residual true, MECCH, ones, no ablation), keep pure M0, M7 with no suffix.
    parts = []
    if dataset != "all_2type_paper":
        parts.append(DS_TAG.get(dataset, dataset))
    if (a.get("residual") is False) or (str(a.get("residual")).lower() == "false"):
        parts.append("nores")
    parts += [k for k in ABL if a.get(k)]
    model = str(a.get("model") or "MECCH")
    if model != "MECCH":
        parts.append(model.split("(")[0])
    ew = a.get("edge_weight") or "ones"
    if ew not in ("ones", "none", None, ""):
        parts.append("ew=%s" % os.path.basename(str(ew)))
    if not parts:
        return base
    return "%s|%s" % (base, "|".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--save_root", default="saves/MECCH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log_dir", default="")
    ap.add_argument("--log_pattern", default="")
    ap.add_argument("--exclude_probe_below_epochs", type=int, default=0,
                    help='Exclude runs whose n_epochs config is less than this value as smoke/timing probes (0=do not exclude)')
    ap.add_argument("--tag_indices", default="",
                    help='The jsonl written by the batch driver (contains tag and dir); if provided, use the tag in the driver as the arm label (the A/B/E/C/D groups of P3 rely on it for distinction)')
    args = ap.parse_args()

    tag_of_dir = {}
    for p in [x.strip() for x in args.tag_indices.split(",") if x.strip()]:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("dir"):
                tag_of_dir[os.path.normpath(rec["dir"])] = rec.get("tag")
    if tag_of_dir:
        print('Loaded %d tag mappings from the driver index' % len(tag_of_dir))

    rows = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        base = os.path.join(args.save_root, ds)
        if not os.path.isdir(base):
            continue
        dirs = sorted([d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d)],
                      key=lambda p: int(os.path.basename(p)) if os.path.basename(p).isdigit() else 10 ** 9)
        for d in dirs:
            ra_path = os.path.join(d, "run_args.json")
            if not os.path.exists(ra_path):
                continue
            a = json.load(open(ra_path, encoding="utf-8"))
            if args.exclude_probe_below_epochs and (a.get("n_epochs") or 0) < args.exclude_probe_below_epochs:
                continue
            arm = arm_label(a.get("edge_feature"), a.get("edge_feature_cols"))
            arm = variant_label(a, ds, arm)
            # tag is kept only as an extra column (the driving tag may collide due to abbreviations; labels are always derived from run_args.json to guarantee uniqueness)
            tag = tag_of_dir.get(os.path.normpath(d)) or tag_of_dir.get(os.path.normpath(os.path.abspath(d))) or ""
            res = read_result(os.path.join(d, "result.txt"))
            prov = {}
            p_path = os.path.join(d, "provenance.json")
            if os.path.exists(p_path):
                prov = json.load(open(p_path, encoding="utf-8"))
            epochs, wall = (res or {}).get("Epochs"), (res or {}).get("WallSeconds")
            if (not epochs) and args.log_dir and args.log_pattern:
                lp = os.path.join(args.log_dir, args.log_pattern.format(ds=ds, arm=arm, seed=a.get("seed")))
                if os.path.exists(lp):
                    n = 0
                    for line in open(lp, encoding="utf-8", errors="ignore"):
                        if line.startswith("Epoch ") and "Val_Acc" in line:
                            n += 1
                    epochs = str(n) if n else ""
            rows.append({
                "dataset": ds, "dir": d, "run": os.path.basename(d), "arm": arm, "tag": tag,
                "seed": a.get("seed"), "feat": a.get("edge_feature"), "cols": a.get("edge_feature_cols"),
                "residual": a.get("residual"), "patience": a.get("patience"), "n_epochs": a.get("n_epochs"),
                "lr": a.get("lr"), "hidden": a.get("hidden_dim"), "mp": a.get("max_mp_length"),
                "acc": (res or {}).get("Acc"), "auroc": (res or {}).get("AUROC"),
                "macro_f1": (res or {}).get("Macro-F1"), "micro_f1": (res or {}).get("Micro-F1"),
                "epochs": epochs, "wall_s": wall, "created_at": prov.get("created_at"),
                "git": (prov.get("git_commit") or "")[:8], "status": "done" if res else "incomplete",
            })

    keys = list(rows[0].keys()) if rows else []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(k, "")) for k in keys) + "\n")
    print('Write out %s (%d runs)' % (os.path.abspath(args.out), len(rows)))
    print("%-22s %-4s %-6s %-4s %8s %8s %8s %7s %8s %6s" %
          ("dataset", "run", "arm", "seed", "Acc", "AUROC", "MacroF1", "epochs", "wall_s", "status"))
    for r in rows:
        print("%-22s %-4s %-6s %-4s %8s %8s %8s %7s %8s %6s"
              % (r["dataset"], r["run"], r["arm"], r["seed"], r["acc"], r["auroc"], r["macro_f1"],
                 r["epochs"], r["wall_s"], r["status"]))


if __name__ == "__main__":
    main()
