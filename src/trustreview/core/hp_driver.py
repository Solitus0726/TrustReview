# P3/T3.5 hyperparameter grid batch runs (single variable, 3 seeds each, main protocol):
# Protocol = all_2type_paper + split grouped by paper + `--residual true` + main case columns `z,gap_q1,halfsim_q1,gap_q3,halfsim_q3`
# (i.e. a single-variable sweep on the M4 config; this way the curve describes the config the paper reports)
# Knobs and levels (non-baseline levels; baseline = lr 0.005 / hidden 64 / n_layers 2 / dropout 0.5 / wd 0.001 / batch 128 / mp 4):
# lr {0.001, 0.006, 0.01}, hidden {32, 96, 128}, n_layers {1, 3}, dropout {0.2, 0.7},
# weight_decay {0, 0.01}, batch_size {64, 256}, max_mp_length {2, 6} -> 14 settings × 3 seeds = 42 runs
# Covers the paper's original conclusion points: lr 0.006 and hidden 96 are both in the grid.
# Usage (server, working dir ~/trustreview/proj):
#   nohup python -u hp_driver.py --gpus 2,1 > ~/trustreview/logs/p3/hp_driver.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
DS = "all_2type_paper"
COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
FEAT = "data/arm_weights/feat_all.npz"
KNOBS = [
    ("lr", ["0.001", "0.006", "0.01"]),
    ("hidden_dim", ["32", "96", "128"]),
    ("n_layers", ["1", "3"]),
    ("dropout", ["0.2", "0.7"]),
    ("weight_decay", ["0", "0.01"]),
    ("batch_size", ["64", "256"]),
    ("max_mp_length", ["2", "6"]),
]


def jobs():
    out = []
    for knob, levels in KNOBS:
        for lv in levels:
            for seed in range(3):
                tag = "HP_%s=%s_s%d" % (knob, lv, seed)
                out.append({"tag": tag, "knob": knob, "level": lv, "seed": seed,
                            "extra": ["--%s" % knob, lv]})
    return out


def run_dirs():
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", DS, "*")))


def key_of(a):
    return (a.get("dataset"), os.path.basename(str(a.get("edge_feature") or "none")),
            a.get("edge_feature_cols") or "", bool(a.get("residual", True)), a.get("seed"),
            a.get("lr"), a.get("hidden_dim"), a.get("n_layers"), a.get("dropout"),
            a.get("weight_decay"), a.get("batch_size"), a.get("max_mp_length"))


def read_result(d):
    out = {}
    p = os.path.join(d, "result.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def level_matches(a, knob, level):
    # Numeric knobs must be compared numerically (--weight_decay 0 is stored as 0.0, so a string comparison against "0" misses it)
    v = a.get(knob, None)
    if v is None:
        return False
    try:
        return float(v) == float(level)
    except (TypeError, ValueError):
        return str(v) == str(level)


def worker(idx, gpu, queue, state, lock, log_dir):
    for job in queue:
        before = set(run_dirs())
        cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification", "-d", DS,
               "-g", str(gpu), "--seed", str(job["seed"]), "--n_epochs", "500", "--patience", "50",
               "--context_encoder", "mean", "--split_by_paper", "--residual", "true",
               "--edge_weight", "ones", "--edge_feature", FEAT, "--edge_feature_cols", COLS] + job["extra"]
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
                if str(a.get("seed")) == str(job["seed"]) and level_matches(a, job["knob"], job["level"]):
                    claimed = d
                    break
            if claimed:
                break
            time.sleep(2)
        res = read_result(claimed) if claimed else {}
        rec = {"tag": job["tag"], "knob": job["knob"], "level": job["level"], "seed": job["seed"],
               "gpu": gpu, "dir": claimed, "rc": rc, "wall_s": round(wall, 1),
               "acc": res.get("Acc"), "auroc": res.get("AUROC"), "macro_f1": res.get("Macro-F1"),
               "epochs": res.get("Epochs"), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "hp_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-22s rc=%s gpu=%d wall=%.0fs acc=%s auroc=%s ep=%s"
              % (job["tag"], rc, gpu, wall, rec["acc"], rec["auroc"], rec["epochs"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--log_dir", default=os.path.expanduser("~/trustreview/logs/p3"))
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]
    all_jobs = jobs()
    # Rotate assignment by knob to avoid piling all of one knob onto a single card
    queues = [[] for _ in gpus]
    for i, j in enumerate(all_jobs):
        queues[i % len(gpus)].append(j)
    print('Queue: %s (%d runs in total)' % ({gpus[i]: len(queues[i]) for i in range(len(gpus))}, len(all_jobs)),
          flush=True)
    state, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(i, gpus[i], queues[i], state, lock, args.log_dir))
               for i in range(len(gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in state if r["rc"] == 0 and r["auroc"]]
    print('=== Hyperparameter grid finished: %d runs, %d succeeded / %d failed ===' % (len(state), len(ok), len(state) - len(ok)),
          flush=True)


if __name__ == "__main__":
    main()
