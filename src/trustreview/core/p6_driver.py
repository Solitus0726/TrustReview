# P6 batch driver: 12 "side configurations" × 76 runs total.
# Key design (the server disk has only ~5.8 GB left, while the other 3.4 TB on the same partition belongs to someone else and cannot be touched):
# Build one graph -> run all runs for that graph -> delete that graph by name -> build the next,
# The peak uses only 1 extra figure (319 MB) instead of 17 (5.7 GB). Figures can be rebuilt deterministically (about 20 s), and the side JSON is already in the repository.
# Safety:
# * Only delete `data/<name created by this driver>`, and the name must start with `p6_` (hard guardrail); never touch existing datasets;
# * Whether each run is complete is claimed from `run_args.json`, so relaunching does not redo finished work;
# * If graph building or any run fails, keep the graph and do not delete it for later inspection (prefer using space over losing evidence).
# Usage (server, working dir ~/trustreview/proj):
#   setsid nohup python -u p6_driver.py --gpus 2,3 > ~/trustreview/logs/p6/driver.log 2>&1 &

import argparse
import glob
import json
import os
import shutil
import subprocess
import time
from datetime import datetime

PROJ = "/workspace/trustreview/proj"
R = "/workspace/trustreview/results"
CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
FEAT = "data/arm_weights/feat_all.npz"
M4COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
LOGDIR = "/workspace/trustreview/logs/p6"
INDEX = os.path.join(LOGDIR, "p6_run_index.jsonl")

ARMS = {
    "M0": {"feat": "none", "cols": ""},
    "M1": {"feat": FEAT, "cols": "z"},
    "M4": {"feat": FEAT, "cols": M4COLS},
}


def configs():
    out = []
    # ---- T6.1 grouped 5-fold: M0/M4, 3 seeds each ----
    for k in range(5):
        out.append({"tag": "T61_fold%d" % k, "ds": "p6_t61_fold%d" % k,
                    "side": "%s/p6_sides/t61_fold%d.json" % (R, k),
                    "jobs": [(a, s) for a in ("M0", "M4") for s in range(3)]})
    # ---- T6.2 source-grouped split: M0/M4, 3 seeds each ----
    out.append({"tag": "T62_source", "ds": "p6_t62_source",
                "side": "%s/p6_sides/t62_source_group.json" % R,
                "jobs": [(a, s) for a in ("M0", "M4") for s in range(3)]})
    # ---- T6.4 row-level split: M0/M1, 10 seeds each (no side_json, use --split row)----
    out.append({"tag": "T64_row", "ds": "p6_t64_row", "side": None, "row_split": True,
                "jobs": [(a, s) for a in ("M0", "M1") for s in range(10)]})
    # ---- T6.5 paired OOF, two versions: 2 arms × 1 seed per fold ----
    for ver in (1, 2):
        for k in range(5):
            out.append({"tag": "T65_v%d_fold%d" % (ver, k), "ds": "p6_t65_v%d_fold%d" % (ver, k),
                        "side": "%s/p6_sides/t65_v%d_fold%d.json" % (R, ver, k),
                        "jobs": [(a, 0) for a in ("M0", "M4")]})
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


def done_map(ds):
    # Claim completed runs from run_args.json: (arm, seed) -> directory
    m = {}
    for d in sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", ds, "*"))):
        ra, rp = os.path.join(d, "run_args.json"), os.path.join(d, "result.txt")
        if not (os.path.exists(ra) and os.path.exists(rp)):
            continue
        try:
            a = json.load(open(ra, encoding="utf-8"))
        except Exception:
            continue
        if int(a.get("n_epochs", 0) or 0) < 10:
            continue
        ef = os.path.basename(str(a.get("edge_feature") or "none"))
        cols = (a.get("edge_feature_cols") or "").strip()
        arm = None
        for name, spec in ARMS.items():
            if ef == os.path.basename(spec["feat"]) and cols == spec["cols"]:
                arm = name
        if arm is None:
            continue
        m[(arm, int(a.get("seed", -1)))] = d
    return m


def next_dir(ds, ds_root):
    n = 1
    while os.path.exists(os.path.join(ds_root, str(n))):
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--cleanup", type=int, default=1, help='Delete a figure after running it (1=delete, 0=keep)')
    ap.add_argument("--only", default="", help='Only run configs matching this prefix (for debugging)')
    args = ap.parse_args()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    os.makedirs(LOGDIR, exist_ok=True)
    os.chdir(PROJ)

    cfgs = configs()
    if args.only:
        cfgs = [c for c in cfgs if c["tag"].startswith(args.only)]
    print('P6: %d configs, %d runs in total; GPU %s; cleanup=%d'
          % (len(cfgs), sum(len(c["jobs"]) for c in cfgs), gpus, args.cleanup), flush=True)

    for cfg in cfgs:
        ds = cfg["ds"]
        if not ds.startswith("p6_"):
            raise SystemExit('Guardrail: refuse to operate on datasets without the p6_ prefix %s' % ds)
        gpath = os.path.join(PROJ, "data", ds)
        dm = done_map(ds)
        todo = [j for j in cfg["jobs"] if j not in dm]
        print("""
######## %s (%s): completed %d, pending %d ########"""
              % (cfg["tag"], ds, len(cfg["jobs"]) - len(todo), len(todo)), flush=True)
        if not os.path.isdir(gpath):
            cmd = ["python", "-u", "build_merged_graph.py", "--csv", CSV, "--dataset_name", ds,
                   "--split", "paper", "--seed", "0"]
            if cfg.get("row_split"):
                cmd = ["python", "-u", "build_merged_graph.py", "--csv", CSV, "--dataset_name", ds,
                       "--split", "row", "--seed", "0"]
            else:
                cmd += ["--side_json", cfg["side"]]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=PROJ, capture_output=True, text=True)
            print('  [build] rc=%d %.1f seconds' % (r.returncode, time.time() - t0), flush=True)
            if r.returncode != 0:
                print("""  !! graph construction failed, preserving state and skipping this configuration
%s
%s""" % (r.stdout[-1500:], r.stderr[-1500:]),
                      flush=True)
                continue
            for line in (r.stdout or "").strip().split("\n")[-3:]:
                print("    " + line, flush=True)
        if not todo:
            print('  This configuration is complete', flush=True)
        # Dispatch by GPU round, waiting for all to finish each round
        ds_root = os.path.join(PROJ, "saves/MECCH", ds)
        os.makedirs(ds_root, exist_ok=True)

        def existing_dirs():
            return {p for p in glob.glob(os.path.join(ds_root, "*")) if os.path.isdir(p)}

        def confirm_dir(before, seed, proc, timeout=120.0):
            # main.py's get_save_path is "iterdir, take max+1, then mkdir"; two processes entering at the same time will collide on the number
            # (hitting it crashes with FileExistsError). So after launching, wait for it to create the directory before launching the next one.
            waited = 0.0
            while waited < timeout:
                for nd in (existing_dirs() - before):
                    ra = os.path.join(nd, "run_args.json")
                    if not os.path.exists(ra):
                        continue
                    try:
                        a = json.load(open(ra, encoding="utf-8"))
                    except Exception:
                        continue
                    if int(a.get("seed", -1)) == seed:
                        return nd, waited
                if proc.poll() is not None:
                    return None, waited
                time.sleep(1.0)
                waited += 1.0
            return None, waited

        failed = 0
        for i in range(0, len(todo), len(gpus)):
            wave = todo[i:i + len(gpus)]
            procs = []
            for j, (arm, seed) in enumerate(wave):
                gpu = gpus[j]
                spec = ARMS[arm]
                cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification",
                       "-d", ds, "-g", gpu, "--seed", str(seed),
                       "--n_epochs", str(args.epochs), "--patience", str(args.patience),
                       "--residual", "true"]
                # Graphs with row-level splits cannot use --split_by_paper: main.py's check_split_mode rejects it outright
                # ("requires splitting by paper, but meta.split=row"). This is the project's built-in guardrail,
                # On its first run in T6.4 it caught failures across all 20 runs of the config; the fix was to my argument passing, not to that guard.
                if not cfg.get("row_split"):
                    cmd += ["--split_by_paper"]
                if spec["feat"] != "none":
                    cmd += ["--edge_feature", spec["feat"], "--edge_feature_cols", spec["cols"]]
                logf = open(os.path.join(LOGDIR, "%s_%s_s%d.log" % (cfg["tag"], arm, seed)), "w")
                before = existing_dirs()
                t0 = time.time()
                p = subprocess.Popen(cmd, cwd=PROJ, stdout=logf, stderr=subprocess.STDOUT)
                dpath, waited = confirm_dir(before, seed, p)
                procs.append({"p": p, "arm": arm, "seed": seed, "gpu": gpu, "dirpath": dpath,
                              "log": logf, "t0": t0})
                print('  -> %s %s seed=%d GPU%s directory %s (confirmed built in %.0f seconds)'
                      % (cfg["tag"], arm, seed, gpu,
                         os.path.basename(dpath) if dpath else '**Unconfirmed**', waited), flush=True)
            for it in procs:
                it["p"].wait()
                it["log"].close()
                dpath = it["dirpath"]
                if dpath is None:
                    dpath = done_map(ds).get((it["arm"], it["seed"]))
                res = read_result(dpath) if dpath else {}
                rec = {"tag": "%s_%s_s%d" % (cfg["tag"], it["arm"], it["seed"]), "arm": it["arm"],
                       "seed": it["seed"], "gpu": it["gpu"], "dataset": ds,
                       "dir": dpath, "dir_num": os.path.basename(dpath) if dpath else None,
                       "rc": it["p"].returncode, "wall_s": round(time.time() - it["t0"], 1),
                       "acc": res.get("Acc"), "auroc": res.get("AUROC"),
                       "epochs": res.get("Epochs"), "finished_at": datetime.now().isoformat(timespec="seconds")}
                if it["p"].returncode != 0:
                    failed += 1
                with open(INDEX, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("  [done] %-22s rc=%d dir=%s wall=%.0fs acc=%s auroc=%s ep=%s"
                      % (rec["tag"], rec["rc"], rec["dir_num"], rec["wall_s"], rec["acc"],
                         rec["auroc"], rec["epochs"]), flush=True)
        # Clean up the graph only if everything succeeds; keep the state on failure
        if args.cleanup and failed == 0 and done_map(ds).keys() >= {(a, s) for a, s in cfg["jobs"]}:
            if os.path.isdir(gpath):
                shutil.rmtree(gpath)
                print('  [cleanup] deleted data/%s (all runs of this config succeeded)' % ds, flush=True)
        elif failed:
            print('  [cleanup] %d runs failed -> **kept** data/%s for investigation' % (failed, ds), flush=True)
        print('  Remaining disk: %s' % subprocess.run(["df", "-h", "/home"], capture_output=True, text=True)
              .stdout.strip().split("\n")[-1], flush=True)

    print("""
############ P6 batch run finished %s ############""" % datetime.now().strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
