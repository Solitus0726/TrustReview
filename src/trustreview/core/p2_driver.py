# P2/T2.1 main-table eight-arm batch driver: one worker per GPU, each running its queue sequentially; after each run, per run_args.json
# Claim the archive directory (do not infer from directory age). Runs that are already done with matching config (M0/M1 seeds 0, 2 from T1.3) are skipped automatically.
# Arm definitions per plan §5.1: M0 no features; M1 z; M2 gap,halfsim; M3 z,gap,halfsim;
# M4 z,gap_q1,halfsim_q1,gap_q3,halfsim_q3 (main configuration); M5 z,sem_gap;
# M6 z,lenz; M7 within-paper permutation of z (feat_all_rand.npz).
# Training config per plan §5.3 baseline: mean / 500 epoch cap / patience 50 / residual true / split_by_paper / edge_weight ones.
# Usage (server, working dir ~/trustreview/proj):
#   nohup python -u p2_driver.py --gpus 2,3 > ~/trustreview/logs/p2/driver.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
DATASET = "all_2type_paper"
ARMS = {
    "M0": (None, None),
    "M1": ("data/arm_weights/feat_all.npz", "z"),
    "M2": ("data/arm_weights/feat_all.npz", "gap,halfsim"),
    "M3": ("data/arm_weights/feat_all.npz", "z,gap,halfsim"),
    "M4": ("data/arm_weights/feat_all.npz", "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"),
    "M5": ("data/arm_weights/feat_sem_all.npz", "z,sem_gap"),
    "M6": ("data/arm_weights/feat_all.npz", "z,lenz"),
    "M7": ("data/arm_weights/feat_all_rand.npz", "z"),
}
SEEDS = {"M5": list(range(5))}
DEFAULT_SEEDS = list(range(10))
# Queue order: remaining M0 seeds first (needed for the T2.4 noise floor), then the main M4 case, then the other arms
ORDER = ["M0", "M4", "M1", "M2", "M3", "M6", "M7", "M5"]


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
    return (ef, a.get("edge_feature_cols") or "", int(a["seed"]) if a.get("seed") is not None else None)


def run_dirs():
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", DATASET, "*")))


def existing_done():
    out = {}
    for d in run_dirs():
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


def build_queue():
    # Each arm is expanded only once; seeds of the same arm are split alternately between two workers to avoid all of one arm crowding one GPU.
    q = [[], []]
    for arm in ORDER:
        seeds = SEEDS.get(arm, DEFAULT_SEEDS)
        for i, s in enumerate(seeds):
            q[i % 2].append((arm, s))
    return q


def worker(idx, gpu, queue, state, lock, log_dir):
    for arm, seed in queue:
        feat, cols = ARMS[arm]
        feat_name = os.path.basename(feat) if feat else "none"
        tag = "p2_%s_s%d" % (arm, seed)
        before = set(run_dirs())
        cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification",
               "-d", DATASET, "-g", str(gpu), "--seed", str(seed), "--n_epochs", "500",
               "--patience", "50", "--context_encoder", "mean", "--residual", "true",
               "--split_by_paper", "--edge_weight", "ones"]
        if feat:
            cmd += ["--edge_feature", feat, "--edge_feature_cols", cols]
        else:
            cmd += ["--edge_feature", "none"]
        t0 = time.time()
        with open(os.path.join(log_dir, tag + ".log"), "w", encoding="utf-8") as fh:
            fh.write("CMD " + " ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.call(cmd, cwd=PROJ, stdout=fh, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        # Claim directory: outside before, find the one whose run_args match this run's (feat, cols, seed)
        claimed = None
        for _ in range(60):
            for d in run_dirs():
                if d in before:
                    continue
                a = run_args_of(d)
                if a and key_of(a) == (feat_name, cols or "", seed):
                    claimed = d
                    break
            if claimed:
                break
            time.sleep(2)
        res = read_result(claimed) if claimed else {}
        rec = {"tag": tag, "arm": arm, "seed": seed, "gpu": gpu, "dir": claimed, "rc": rc,
               "wall_s": round(wall, 1), "feat": feat_name, "cols": cols,
               "acc": res.get("Acc"), "auroc": res.get("AUROC"), "macro_f1": res.get("Macro-F1"),
               "epochs": res.get("Epochs"), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "p2_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-10s rc=%s dir=%s wall=%.0fs acc=%s auroc=%s epochs=%s"
              % (tag, rc, claimed, wall, rec["acc"], rec["auroc"], rec["epochs"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--log_dir", default=os.path.expanduser("~/trustreview/logs/p2"))
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]

    done = existing_done()
    q = build_queue()
    total = sum(len(x) for x in q)
    skipped = 0
    for queue in q:
        keep = []
        for arm, seed in queue:
            feat, cols = ARMS[arm]
            k = (os.path.basename(feat) if feat else "none", cols or "", seed)
            if k in done:
                skipped += 1
                print('[skip] %s seed %d already has a completed run: %s' % (arm, seed, done[k]), flush=True)
            else:
                keep.append((arm, seed))
        queue[:] = keep
    total = sum(len(x) for x in q)
    print('Queue: %s (%d new runs in total, skipping %d completed)'
          % ({g: len(q[i]) for i, g in enumerate(gpus)}, total, skipped), flush=True)

    state, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(i, gpus[i], q[i], state, lock, args.log_dir), daemon=False)
               for i in range(len(gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print('=== All finished: %d runs ===' % len(state), flush=True)
    ok = [r for r in state if r["rc"] == 0 and r["auroc"]]
    print('Succeeded %d / Failed %d' % (len(ok), len(state) - len(ok)), flush=True)


if __name__ == "__main__":
    main()
