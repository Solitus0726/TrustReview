# P3 batch driver: A/B/E (two-class graphs, short) + C/D (three-class graphs, long) + later F and hyperparameter grid.
# Same approach as the P2 driver: one worker per GPU, each running its queue sequentially; after each run, claim the archive directory according to run_args.json;
# Runs that are complete and have a matching config are skipped automatically (this script skips A1/A4 and the two reused cells in group B).
# Usage (server, working dir ~/trustreview/proj):
#   nohup python -u p3_driver.py --gpus 0,2,3 > ~/trustreview/logs/p3/driver.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
DS2 = "all_2type_paper"
DS3 = "all_3type_paper"
M4COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"


def short_cols(cols):
    return cols.replace(",", "+").replace("z+", "").replace("+z", "")[:28]


def build_queues():
    # ---- Group A: feature components (3 seeds each; A1=`z`=M1, A4=`gap,halfsim`=M2 reuse the main table, not rerun)----
    a = []
    for cols in ["gap", "halfsim", "z,gap", "z,halfsim", "gap_q1,halfsim_q1,gap_q3,halfsim_q3"]:
        for s in range(3):
            a.append(dict(tag="A_%s_s%d" % (short_cols(cols), s), dataset=DS2, feat="feat_all.npz",
                          cols=cols, seed=s, group="A"))
    # ---- Group B: injection pathway (M4 as feature = reuse M4, random score as feature = reuse M7)----
    b = []
    for s in range(3):
        b.append(dict(tag="B_edgeweight_s%d" % s, dataset=DS2, feat=None, cols=None, seed=s,
                      edge_weight="data/arm_weights/w_M4.npz", group="B"))
        b.append(dict(tag="B_both_s%d" % s, dataset=DS2, feat="feat_all.npz", cols=M4COLS, seed=s,
                      edge_weight="data/arm_weights/w_M4.npz", group="B"))
    # ---- Group E: internal feature form (3 seeds each)----
    e = []
    for tag, f, c in [("E_oddgap", "feat_all.npz", "z,oddgap"),
                      ("E_spread", "feat_all.npz", "z,gap,halfsim,spread"),
                      ("E_3cuts", "feat_all.npz", "z,gap,halfsim,gap_q1,halfsim_q1,gap_q3,halfsim_q3"),
                      ("E_sent", "feat_all_sent.npz", "z,gap,halfsim"),
                      ("E_med", "feat_all.npz", "z,gap_med,halfsim_med"),
                      ("E_min", "feat_all.npz", "z,gap_min,halfsim_min")]:
        for s in range(3):
            e.append(dict(tag="%s_s%d" % (tag, s), dataset=DS2, feat=f, cols=c, seed=s, group="E"))
    # ---- Group C: graph structure (5 seeds each; the main-case cell reuses main table M0)----
    c = []
    for s in range(5):
        c.append(dict(tag="C_3type_res_s%d" % s, dataset=DS3, feat=None, cols=None, seed=s,
                      residual=True, group="C"))
        c.append(dict(tag="C_3type_nores_s%d" % s, dataset=DS3, feat=None, cols=None, seed=s,
                      residual=False, group="C"))
        c.append(dict(tag="C_2type_nores_s%d" % s, dataset=DS2, feat=None, cols=None, seed=s,
                      residual=False, group="C"))
    # ---- Group D: relation ablation on three graph types (3 seeds each)----
    d = []
    for flag, name in [("--no_ewrite", "D_no_ewrite"), ("--no_eabout", "D_no_eabout"),
                       ("--no_ereview", "D_no_ereview")]:
        for s in range(3):
            d.append(dict(tag="%s_s%d" % (name, s), dataset=DS3, feat=None, cols=None, seed=s,
                          residual=True, extra=[flag], group="D"))
    return {"short": a + b + e, "C_3type": [x for x in c if x["dataset"] == DS3],
            "C_2type_nores": [x for x in c if x["dataset"] == DS2], "D": d}


def run_args_of(d):
    p = os.path.join(d, "run_args.json")
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def key_of(a):
    ef = a.get("edge_feature") or "none"
    ef = "none" if ef in ("none", None, "") else os.path.basename(str(ef))
    ew = a.get("edge_weight") or "ones"
    ew = "ones" if ew in ("ones", None, "") else os.path.basename(str(ew))
    return (a.get("dataset"), ef, a.get("edge_feature_cols") or "", ew,
            bool(a.get("residual", True)), int(a["seed"]) if a.get("seed") is not None else None)


def run_dirs(dataset):
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", dataset, "*")))


def existing_done(datasets):
    out = {}
    for ds in datasets:
        for d in run_dirs(ds):
            a = run_args_of(d)
            if a and os.path.exists(os.path.join(d, "result.txt")):
                out[key_of(a)] = d
    return out


def read_result(d):
    out = {}
    p = os.path.join(d, "result.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def worker(idx, gpu, queue, state, lock, log_dir):
    for job in queue:
        feat = job.get("feat")
        cols = job.get("cols")
        ew = job.get("edge_weight", "ones")
        residual = job.get("residual", True)
        before = set(run_dirs(job["dataset"]))
        cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification",
               "-d", job["dataset"], "-g", str(gpu), "--seed", str(job["seed"]),
               "--n_epochs", "500", "--patience", "50", "--context_encoder", "mean",
               "--split_by_paper", "--edge_weight", ew,
               "--residual", "true" if residual else "false"]
        if feat:
            cmd += ["--edge_feature", "data/arm_weights/" + feat, "--edge_feature_cols", cols]
        else:
            cmd += ["--edge_feature", "none"]
        cmd += job.get("extra", [])
        t0 = time.time()
        with open(os.path.join(log_dir, job["tag"] + ".log"), "w", encoding="utf-8") as fh:
            fh.write("CMD " + " ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.call(cmd, cwd=PROJ, stdout=fh, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        claimed = None
        want = (job["dataset"], "none" if not feat else feat,
                cols or "", "ones" if ew == "ones" else os.path.basename(ew), residual, job["seed"])
        for _ in range(60):
            for d in run_dirs(job["dataset"]):
                if d in before:
                    continue
                a = run_args_of(d)
                if a and key_of(a) == want:
                    claimed = d
                    break
            if claimed:
                break
            time.sleep(2)
        res = read_result(claimed) if claimed else {}
        rec = {"tag": job["tag"], "group": job.get("group"), "dataset": job["dataset"], "seed": job["seed"],
               "gpu": gpu, "dir": claimed, "rc": rc, "wall_s": round(wall, 1),
               "feat": feat, "cols": cols, "edge_weight": ew, "residual": residual,
               "extra": job.get("extra", []), "acc": res.get("Acc"), "auroc": res.get("AUROC"),
               "macro_f1": res.get("Macro-F1"), "epochs": res.get("Epochs"),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "p3_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-22s rc=%s gpu=%d dir=%s wall=%.0fs acc=%s auroc=%s ep=%s"
              % (job["tag"], rc, gpu, claimed, wall, rec["acc"], rec["auroc"], rec["epochs"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,2,3")
    ap.add_argument("--log_dir", default=os.path.expanduser("~/trustreview/logs/p3"))
    ap.add_argument("--exclude_tags", default="", help='These tags are not run (used to avoid in-flight runs on restart)')
    ap.add_argument("--rebalance", action="store_true",
                    help='Restart schedule: long tasks (three types of graphs + C/D) split evenly across the first two GPUs, short tasks (A/B/E + two types of graphs without residuals) all go to the last GPU')
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]
    q = build_queues()
    if args.rebalance:
        # Three-type graph and group D are long tasks; short tasks (two-type graph) finish quickly, so give short tasks a dedicated GPU so they are not blocked by long tasks
        long_jobs = q["C_3type"] + q["D"]
        short_jobs = q["short"] + q["C_2type_nores"]
        plan = [long_jobs[0::2], long_jobs[1::2], short_jobs]
    else:
        plan = [q["C_3type"][:5], q["D"], q["short"] + q["C_3type"][5:] + q["C_2type_nores"]]
    plan = plan[:len(gpus)]
    excl = {t.strip() for t in args.exclude_tags.split(",") if t.strip()}
    if excl:
        for queue in plan:
            queue[:] = [j for j in queue if j["tag"] not in excl]
        print('Excluded %d by --exclude_tags: %s' % (len(excl), sorted(excl)), flush=True)

    done = existing_done({DS2, DS3})
    for queue in plan:
        keep = []
        for job in queue:
            want = (job["dataset"], "none" if not job.get("feat") else job["feat"], job.get("cols") or "",
                    "ones" if job.get("edge_weight", "ones") == "ones"
                    else os.path.basename(job["edge_weight"]), job.get("residual", True), job["seed"])
            if want in done:
                print('[skip] %s already has a completed run: %s' % (job["tag"], done[want]), flush=True)
            else:
                keep.append(job)
        queue[:] = keep
    print('Queue: %s' % {gpus[i]: len(plan[i]) for i in range(len(plan))}, flush=True)

    state, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(i, gpus[i], plan[i], state, lock, args.log_dir),
                                daemon=False) for i in range(len(plan))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in state if r["rc"] == 0 and r["auroc"]]
    print('=== All finished: %d runs, %d succeeded / %d failed ===' % (len(state), len(ok), len(state) - len(ok)),
          flush=True)


if __name__ == "__main__":
    main()
