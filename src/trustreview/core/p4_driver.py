# P4 batch driver. Skip key = (dataset, feature file, injection column, model, residual, seed, patience, ablation switch)
# -- include model and patience to avoid key collisions with existing arms (P3 hit this twice: a hyperparameter run collided with M4, and patience500 collided with patience50).
# Usage (server, working dir ~/trustreview/proj):
#   setsid nohup python -u p4_driver.py --gpus 2,3 > ~/trustreview/logs/p4/driver_p4.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
FEAT_SEM = "data/arm_weights/feat_sem_all.npz"
ABL = ("no_text", "no_ewrite", "no_eabout", "no_ereview")
MIN_EPOCHS = 10


def jobs():
    out = []
    # T4.3 semantic arm: M5 (z,sem_gap) already ran 5 seeds in the P2 main table; here add the "with sem_spread" version, 5 seeds
    for seed in range(5):
        out.append({"tag": "T43_sem_spread_s%d" % seed, "kind": "main", "dataset": "all_2type_paper",
                    "seed": seed, "feat": FEAT_SEM, "cols": "z,sem_gap,sem_spread",
                    "model": "MECCH", "residual": "true", "patience": 50, "abl": []})
    # T4.2 length matching: end-to-end retrain M0 and M4, 3 seeds each, on the matched-subset graph (all_2type_paper_lmatch, 7300 rows)
    LM = "all_2type_paper_lmatch"
    for seed in range(3):
        out.append({"tag": "T42_lm_M0_s%d" % seed, "kind": "main", "dataset": LM, "seed": seed,
                    "feat": "none", "cols": "", "model": "MECCH", "residual": "true",
                    "patience": 50, "abl": []})
    for seed in range(3):
        out.append({"tag": "T42_lm_M4_s%d" % seed, "kind": "main", "dataset": LM, "seed": seed,
                    "feat": "data/arm_weights/feat_all.npz",
                    "cols": "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3", "model": "MECCH",
                    "residual": "true", "patience": 50, "abl": []})
    return out


def run_dirs(ds):
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", ds, "*")))


def key_of(a):
    ef = a.get("edge_feature") or "none"
    return (a.get("dataset"), "none" if ef in ("none", "") else os.path.basename(str(ef)),
            a.get("edge_feature_cols") or "", str(a.get("model") or "MECCH"),
            str(a.get("residual", True)).lower(), int(a.get("seed", -1)),
            int(a.get("patience", 50)), tuple(bool(a.get(k)) for k in ABL))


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
    for d in run_dirs("all_2type_paper") + run_dirs("all_3type_paper"):
        if not os.path.exists(os.path.join(d, "result.txt")):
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
    return (job["dataset"], os.path.basename(job["feat"]) if job["feat"] not in ("", "none") else "none",
            job["cols"], job["model"], job["residual"], job["seed"], job["patience"],
            tuple(k in job["abl"] for k in ABL))


def worker(gpu, queue, state, lock, log_dir):
    for job in queue:
        ds = job["dataset"]
        before = set(run_dirs(ds))
        cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification", "-d", ds,
               "-g", str(gpu), "--seed", str(job["seed"]), "--n_epochs", "500",
               "--patience", str(job["patience"]), "--context_encoder", "mean",
               "--split_by_paper", "--residual", job["residual"], "--edge_weight", "ones",
               "--edge_feature", job["feat"], "--edge_feature_cols", job["cols"]]
        for a in job["abl"]:
            cmd.append("--" + a)
        t0 = time.time()
        with open(os.path.join(log_dir, job["tag"] + ".log"), "w", encoding="utf-8") as fh:
            fh.write("CMD " + " ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.call(cmd, cwd=PROJ, stdout=fh, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        claimed = None
        for _ in range(30):
            for d in run_dirs(ds):
                if d in before:
                    continue
                p = os.path.join(d, "run_args.json")
                if not os.path.exists(p):
                    continue
                a = json.load(open(p, encoding="utf-8"))
                if str(a.get("seed")) == str(job["seed"]):
                    claimed = d
                    break
            if claimed:
                break
            time.sleep(2)
        res = read_result(claimed) if claimed else {}
        rec = {"tag": job["tag"], "seed": job["seed"], "gpu": gpu, "dir": claimed, "rc": rc,
               "wall_s": round(wall, 1), "acc": res.get("Acc"), "auroc": res.get("AUROC"),
               "epochs": res.get("Epochs"), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "p4_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-22s rc=%s gpu=%d wall=%.0fs acc=%s auroc=%s ep=%s"
              % (job["tag"], rc, gpu, wall, rec["acc"], rec["auroc"], rec["epochs"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--log_dir", default=os.path.expanduser("~/trustreview/logs/p4"))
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
        print('  Reuse %-22s <- %s' % (j["tag"], done[job_key(j)]), flush=True)
    if not todo:
        print('=== P4 batch run: queue fully completed ===', flush=True)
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
    print('=== P4 batch run finished: %d runs, %d succeeded / %d failed; median wall clock per run %.0f seconds ==='
          % (len(state), len(ok), len(state) - len(ok), walls[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
