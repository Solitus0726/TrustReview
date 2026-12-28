# P3 fairness reinforcement (approved by user 2026-09-22, items two and three of three):
# 1 rerun the relation ablation for group D on the paper's original base (three graph types + no residual), 3 seeds each = 9 runs
# -- originally group D ran on "three graph types + residual", not the same base as the paper's setup (three graph types + no residual),
# Using it to refute Table 3 of the paper will be challenged as "the base models are different"
# 2 patience 500 robustness check (1 seed each): three-type graph + residual and three-type graph without residual, each run for the full 500 epochs
# -- answers "were the three graph types undertrained". Note that it changes the selection rule, so it can only be reported separately as a robustness check,
# Do not replace the numbers in the C/D group tables (otherwise only the three-type graph arm gets a relaxed selection opportunity, breaking comparability with the two-type graph arm)
#
# The skip key must include patience and the three ablation switches, otherwise this batch collides with existing M0|3t / M0|3t|nores keys.
# Key = (dataset, feat, cols, model, residual, seed, patience, no_ewrite, no_eabout, no_ereview)
# Usage (server, working dir ~/trustreview/proj):
#   setsid nohup python -u p3_fairness_driver.py --gpus 2,3 > ~/trustreview/logs/p3/driver6.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
DS = "all_3type_paper"
ABL = ["no_ewrite", "no_eabout", "no_ereview"]
MIN_EPOCHS = 10


def jobs():
    out = []
    # 1 group D switches base (three graph types + no residual), three relation ablations with 3 seeds each
    for a in ABL:
        for seed in range(3):
            out.append({"tag": "D_nores_%s_s%d" % (a.replace("no_", ""), seed), "seed": seed,
                        "residual": "false", "patience": 50, "abl": [a], "kind": "abl"})
    # 2 patience 500 robustness check (1 seed each): one run with residual on and one with residual off
    out.append({"tag": "P500_3t_res_s0", "seed": 0, "residual": "true", "patience": 500,
                "abl": [], "kind": "p500"})
    out.append({"tag": "P500_3t_nores_s0", "seed": 0, "residual": "false", "patience": 500,
                "abl": [], "kind": "p500"})
    return out


def run_dirs():
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", DS, "*")))


def key_of(a):
    return (a.get("dataset"), str(a.get("residual")).lower(), int(a.get("seed", -1)),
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
    for d in run_dirs():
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
    res = job["residual"] == "true"
    return (DS, str(res).lower(), job["seed"], job["patience"],
            tuple(k in job["abl"] for k in ABL))


def worker(gpu, queue, state, lock, log_dir):
    for job in queue:
        before = set(run_dirs())
        cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification", "-d", DS,
               "-g", str(gpu), "--seed", str(job["seed"]), "--n_epochs", "500",
               "--patience", str(job["patience"]), "--context_encoder", "mean",
               "--split_by_paper", "--residual", job["residual"], "--edge_weight", "ones",
               "--edge_feature", "none"]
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
            for d in run_dirs():
                if d in before:
                    continue
                p = os.path.join(d, "run_args.json")
                if not os.path.exists(p):
                    continue
                a = json.load(open(p, encoding="utf-8"))
                if (str(a.get("seed")) == str(job["seed"])
                        and int(a.get("patience", 50)) == job["patience"]):
                    claimed = d
                    break
            if claimed:
                break
            time.sleep(2)
        res = read_result(claimed) if claimed else {}
        rec = {"tag": job["tag"], "kind": job["kind"], "seed": job["seed"], "gpu": gpu,
               "dir": claimed, "rc": rc, "wall_s": round(wall, 1), "acc": res.get("Acc"),
               "auroc": res.get("AUROC"), "epochs": res.get("Epochs"),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "p3_fairness_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-22s rc=%s gpu=%d wall=%.0fs acc=%s auroc=%s ep=%s"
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
        print('  Reuse %-22s <- %s' % (j["tag"], done[job_key(j)]), flush=True)
    if not todo:
        print('=== P3 fairness reinforcement: queue fully completed ===', flush=True)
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
    print('=== P3 fairness reinforcement finished: %d runs, %d succeeded / %d failed; median wall clock per run %.0f seconds ==='
          % (len(state), len(ok), len(state) - len(ok), walls[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
