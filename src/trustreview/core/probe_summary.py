# Summary script for the control-variable probe: condenses the key evidence of a run into one line of JSON for direct citation in the probe report.
# Watch three things: the validation trajectory (is it learning), the dispersion of test outputs (is it a constant predictor), and which graph / parameter set this run used.
# Usage (server, working dir ~/trustreview/proj):
#   python probe_summary.py --tag A --log logs/probe1/A.log --run_dir saves/MECCH/probeA_full_row_all/1

import argparse
import json
import re
from pathlib import Path

import numpy as np

EPOCH_RE = re.compile(
    r"^Epoch (\d+) \| Val_Acc ([\d.]+) \| Val_AUROC ([\d.]+) \| Macro-F1 ([\d.]+) \| Micro-F1 ([\d.]+) \| Val_Loss ([\d.]+)")


def parse_epochs(log_path):
    rows = []
    p = Path(log_path)
    if not p.is_file():
        return rows
    text = p.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n")
    for line in text.splitlines():
        m = EPOCH_RE.match(line.strip())
        if m:
            rows.append({"epoch": int(m.group(1)), "val_acc": float(m.group(2)), "val_auroc": float(m.group(3)),
                         "macro_f1": float(m.group(4)), "val_loss": float(m.group(6))})
    return rows


def parse_final_report(text):
    # Test-set metrics printed at the end of training (using the best checkpoint selected on validation)
    out = {}
    for line in text.replace("\r", "\n").splitlines():
        m = re.match(r"^(Acc|AUROC|Macro-F1|Micro-F1|BinAcc|BinF1|BinAUC): ([\d.]+)\s*$", line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default=None, help='Additionally write this row to that jsonl file')
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out = {"tag": args.tag, "run_dir": str(run_dir), "log": args.log}

    ra = run_dir / "run_args.json"
    if ra.is_file():
        d = json.loads(ra.read_text(encoding="utf-8"))
        out["args"] = {k: d.get(k) for k in ("dataset", "seed", "edge_weight", "edge_feature", "max_mp_length",
                                             "n_epochs", "patience", "lr", "hidden_dim", "n_layers", "dropout",
                                             "context_encoder", "metapath_fusion", "layer_norm", "split_by_paper")}
    else:
        out["args"] = None

    pv = run_dir / "provenance.json"
    if pv.is_file():
        d = json.loads(pv.read_text(encoding="utf-8"))
        gm = d.get("graph_meta_summary") or {}
        feat = gm.get("feature") or {}
        out["graph"] = {"meta_path": d.get("graph_meta_path"), "script": gm.get("script"),
                        "split": gm.get("split"), "num_papers": gm.get("num_papers"),
                        "num_reviews": gm.get("num_reviews"), "ntypes": gm.get("ntypes"),
                        "feature_fit_scope": feat.get("fit_scope"), "split_sizes": gm.get("split_sizes"),
                        "label_counts": gm.get("label_counts"), "graph_sha256": gm.get("graph_sha256"),
                        "argv": d.get("argv")}
    else:
        out["graph"] = None

    ep = parse_epochs(args.log)
    out["epochs_ran"] = len(ep)
    if ep:
        best = max(ep, key=lambda r: r["val_acc"])
        out["val_acc_first"] = ep[0]["val_acc"]
        out["val_auroc_first"] = ep[0]["val_auroc"]
        out["val_acc_last"] = ep[-1]["val_acc"]
        out["val_auroc_last"] = ep[-1]["val_auroc"]
        out["val_loss_last"] = ep[-1]["val_loss"]
        out["val_acc_best"] = best["val_acc"]
        out["val_acc_best_epoch"] = best["epoch"]
        out["val_auroc_best"] = best["val_auroc"]

    tp = run_dir / "test_predictions.npz"
    if tp.is_file():
        z = np.load(tp, allow_pickle=False)
        prob = np.asarray(z["prob"], dtype=np.float64)[:, 1]
        logits = np.asarray(z["logits"], dtype=np.float64)
        y = np.asarray(z["label"], dtype=np.int64)
        pred = (prob > 0.5).astype(np.int64)
        out["test"] = {"n": int(len(y)), "prob_unique": int(len(np.unique(np.round(prob, 6)))),
                       "prob_min": float(prob.min()), "prob_max": float(prob.max()),
                       "logit_std_across_nodes": float(logits.std(axis=0).max()),
                       "pred_pos": int(pred.sum()), "true_pos": int(y.sum()),
                       "acc": float((pred == y).mean())}
    else:
        out["test"] = None

    log_text = Path(args.log).read_text(encoding="utf-8", errors="ignore") if Path(args.log).is_file() else ""
    out["test_report"] = parse_final_report(log_text)

    line = json.dumps(out, ensure_ascii=False)
    print(line)
    if args.out:
        with open(args.out, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

if __name__ == "__main__":
    main()
