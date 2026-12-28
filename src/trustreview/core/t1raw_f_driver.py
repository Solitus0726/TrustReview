# P3 two additional blocks (decided by user 2026-09-22):
# 1 Column-aligned T1-raw: MLP + 5 raw columns (one-to-one with the 5 columns of M4), 5 seeds
# -- original T1-raw used 7 columns, not matching T1-z's 5 columns, so "how much the reference frame itself is worth" was not a strictly controlled comparison
# 2 Extend group F to 5 seeds (originally 3 seeds; the lower bound of the F − M4 interval, 0.0060, did not clear +0.01)
#
# Key: the skip key must include model. The original driver keyed on (dataset, feature file, injection column, residual, seed),
# Both blocks use the same 5 raw columns, only the model differs (MLP vs MECCH); without model in the key they would be misjudged as "already done".
# Key = (dataset, feature file basename, injection column, model, seed).
# Usage (server, working dir ~/trustreview/proj):
#   setsid nohup python -u t1raw_f_driver.py --gpus 2,3 > ~/trustreview/logs/p3/driver5.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
DS = "all_2type_paper"
FEAT = "data/arm_weights/feat_all.npz"
RAW5 = "s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"
MIN_EPOCHS = 10


def jobs():
    out = []
    for seed in range(5):
        out.append({"tag": "T1raw5_s%d" % seed, "kind": "mlp", "seed": seed, "model": "MLP",
                    "cols": RAW5, "arm": "T1-raw"})
    for seed in (3, 4):
        out.append({"tag": "F_learnref_s%d" % seed, "kind": "main", "seed": seed, "model": "MECCH",
                    "cols": RAW5, "arm": None})
    return out


def run_dirs():
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", DS, "*")))


def key_of(a):
    ef = a.get("edge_feature") or "none"
    return (a.get("dataset"), "none" if ef in ("none", "") else os.path.basename(str(ef)),
            a.get("edge_feature_cols") or "", str(a.get("model") or "MECCH"), int(a.get("seed", -1)))


def read_result(d):
    out = {}
    p = os.path.join(d, "result.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def existing_done():
    done = {}
    for d in run_dirs():
        rp = os.path.join(d, "result.txt")
        if not os.path.exists(rp):
            continue
        try:
            if int(read_result(d).get("Epochs", 0)) < MIN_EPOCHS:
                continue
        except (TypeError, ValueError):
            continue
        p = os.path.join(d, "run_args.json")
        if not os.path.exists(p):
            continue
        try:
            done[key_of(json.load(open(p, encoding="utf-8")))] = d
        except Exception:
            continue
    return done


def job_key(job):
    return (DS, os.path.basename(FEAT), job["cols"], job["model"], job["seed"])


def worker(gpu, queue, state, lock, log_dir):
    for job in queue:
        before = set(run_dirs())
        if job["kind"] == "mlp":
            cmd = ["python", "-u", "mlp_arm.py", "--dataset", DS, "--gpu", str(gpu),
                   "--seed", str(job["seed"]), "--arm", job["arm"], "--feat", FEAT,
                   "--cols", job["cols"]]
        else:
            cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification", "-d", DS,
                   "-g", str(gpu), "--seed", str(job["seed"]), "--n_epochs", "500", "--patience", "50",
                   "--context_encoder", "mean", "--split_by_paper", "--residual", "true",
                   "--edge_weight", "ones", "--edge_feature", FEAT, "--edge_feature_cols", job["cols"],
                   "--learnable_ref", "true"]
        t0 = time.time()
        with open(os.path.join(log_dir, job["tag"] + ".log"), "w", encoding="utf-8") as fh:
            fh.write("CMD " + " ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.call(cmd, cwd=PROJ, stdout=fh, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        claimed = None
        for _ in range(30):
            for d in run_dirs():
                if d in before:
                    continue
                p = os.path.join(d, "run_args.json")
                if not os.path.exists(p):
                    continue
                a = json.load(open(p, encoding="utf-8"))
                if str(a.get("seed")) == str(job["seed"]) and str(a.get("model") or "MECCH") == job["model"]:
                    claimed = d
                    break
            if claimed:
                break
            time.sleep(2)
        res = read_result(claimed) if claimed else {}
        rec = {"tag": job["tag"], "kind": job["kind"], "model": job["model"], "seed": job["seed"],
               "gpu": gpu, "dir": claimed, "rc": rc, "wall_s": round(wall, 1),
               "acc": res.get("Acc"), "auroc": res.get("AUROC"), "epochs": res.get("Epochs"),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "t1raw_f_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-16s rc=%s gpu=%d wall=%.0fs acc=%s auroc=%s ep=%s"
              % (job["tag"], rc, gpu, wall, rec["acc"], rec["auroc"], rec["epochs"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--log_dir", default=os.path.expanduser("~/trustreview/logs/p3"))
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]

    all_jobs = jobs()
    done = existing_done()
    todo, reused = [], []
    for j in all_jobs:
        (reused if job_key(j) in done else todo).append(j)
    print('Total tasks %d; completed and reusable %d; to run %d' % (len(all_jobs), len(reused), len(todo)), flush=True)
    for j in reused:
        print('  Reuse %-16s <- %s' % (j["tag"], done[job_key(j)]), flush=True)
    if not todo:
        print('=== P3 patch: queue fully completed ===', flush=True)
        return

    queues = [[] for _ in gpus]
    for i, j in enumerate(todo):
        queues[i % len(gpus)].append(j)
    print('Queue: %s' % {gpus[i]: [x["tag"] for x in queues[i]] for i in range(len(gpus))}, flush=True)

    state, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(gpus[i], queues[i], state, lock, args.log_dir))
               for i in range(len(gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in state if r["rc"] == 0 and r["auroc"]]
    walls = sorted(r["wall_s"] for r in ok)
    print('=== P3 patch finished: %d runs, %d succeeded / %d failed; median wall clock per run %.0f seconds ==='
          % (len(state), len(ok), len(state) - len(ok), walls[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
