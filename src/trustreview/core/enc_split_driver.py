# P3 remaining closing batch runs (T3.5 encoder block and train-set ratio block), same protocol as hp_driver:
# Main case config = split grouped by paper + `--residual true` + main case's five columns `z,gap_q1,halfsim_q1,gap_q3,halfsim_q3`
# + `--edge_weight ones`, varying only "node text feature source" or "train/validation/test ratio".
# Encoder blocks: all-MiniLM-L6-v2 / bge-base / bge-large, three graphs × 3 seeds = 9 runs
# Split blocks: 60/20/20, 70/15/15, 80/10/10 × 3 seeds = 9 runs
# (70/15/15 is the primary graph all_2type_paper; main table M4 already has seeds 0-9, which the skip logic reuses automatically)
# Skip logic: scan saves/MECCH/<dataset>/*/run_args.json for (dataset, edge feature file, injection column, residual, seed)
# Any run with the same 5-tuple and an existing result.txt is skipped, so the rerun driver does not waste work.
# Usage (server, working dir ~/trustreview/proj):
#   setsid nohup python -u enc_split_driver.py --gpus 2,3 > ~/trustreview/logs/p3/driver3.log 2>&1 &

import argparse
import glob
import json
import os
import subprocess
import threading
import time

PROJ = os.path.expanduser("~/trustreview/proj")
COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
# Group F (T3.3): the raw values of the same five columns, passed to the learnable reference frame (replacing the fixed within-paper z)
RAW_COLS = "s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"
FEAT = "data/arm_weights/feat_all.npz"
ENC_GRAPHS = ["enc_minilm", "enc_bgebase", "enc_bgelarge"]
SPLIT_GRAPHS = ["all_2type_paper", "all_2type_paper_r6020", "all_2type_paper_r8010"]
F_GRAPH = "all_2type_paper"
MIN_EPOCHS = 10


def jobs():
    out = []
    for ds in ENC_GRAPHS:
        for seed in range(3):
            out.append({"tag": "ENC_%s_s%d" % (ds.replace("enc_", ""), seed),
                        "dataset": ds, "seed": seed, "block": "encoder", "cols": COLS, "extra": []})
    for ds in SPLIT_GRAPHS:
        for seed in range(3):
            out.append({"tag": "SPLIT_%s_s%d" % (ds.replace("all_2type_paper", "main").strip("_") or "main", seed),
                        "dataset": ds, "seed": seed, "block": "split", "cols": COLS, "extra": []})
    for seed in range(3):
        out.append({"tag": "F_learnref_s%d" % seed, "dataset": F_GRAPH, "seed": seed, "block": "refframe",
                    "cols": RAW_COLS, "extra": ["--learnable_ref", "true"]})
    return out


def run_dirs(ds):
    return sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", ds, "*")))


def key_of(a):
    ef = a.get("edge_feature") or "none"
    return (a.get("dataset"), "none" if ef in ("none", "") else os.path.basename(str(ef)),
            a.get("edge_feature_cols") or "", bool(a.get("residual", True)), int(a.get("seed", -1)))


def existing_done():
    # Set of 5-tuples for runs that are complete (result.txt exists and epochs >= MIN_EPOCHS).
    # The epoch threshold excludes smoke/timing probes (a real run with patience 50 cannot have fewer than 50 epochs),
    # Otherwise a 2-epoch probe would make the corresponding seed be misjudged as "completed" and never run.
    done = set()
    for ds in set(ENC_GRAPHS + SPLIT_GRAPHS):
        for d in run_dirs(ds):
            rp = os.path.join(d, "result.txt")
            if not os.path.exists(rp):
                continue
            try:
                ep = int(read_result(d).get("Epochs", 0))
            except (TypeError, ValueError):
                continue
            if ep < MIN_EPOCHS:
                continue
            p = os.path.join(d, "run_args.json")
            if not os.path.exists(p):
                continue
            try:
                done.add(key_of(json.load(open(p, encoding="utf-8"))))
            except Exception:
                continue
    return done


def read_result(d):
    out = {}
    p = os.path.join(d, "result.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def job_key(job):
    return (job["dataset"], os.path.basename(FEAT), job["cols"], True, job["seed"])


def worker(gpu, queue, state, lock, log_dir):
    for job in queue:
        ds = job["dataset"]
        before = set(run_dirs(ds))
        cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification", "-d", ds,
               "-g", str(gpu), "--seed", str(job["seed"]), "--n_epochs", "500", "--patience", "50",
               "--context_encoder", "mean", "--split_by_paper", "--residual", "true",
               "--edge_weight", "ones", "--edge_feature", FEAT,
               "--edge_feature_cols", job["cols"]] + list(job.get("extra") or [])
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
        rec = {"tag": job["tag"], "block": job["block"], "dataset": ds, "seed": job["seed"],
               "gpu": gpu, "dir": claimed, "rc": rc, "wall_s": round(wall, 1),
               "acc": res.get("Acc"), "auroc": res.get("AUROC"), "macro_f1": res.get("Macro-F1"),
               "epochs": res.get("Epochs"), "wall_result": res.get("WallSeconds"),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            state.append(rec)
            with open(os.path.join(log_dir, "enc_split_run_index.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[done] %-24s rc=%s gpu=%d wall=%.0fs acc=%s auroc=%s ep=%s"
              % (job["tag"], rc, gpu, wall, rec["acc"], rec["auroc"], rec["epochs"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--log_dir", default=os.path.expanduser("~/trustreview/logs/p3"))
    ap.add_argument("--smoke", action="store_true", help='Only run 2 rounds to verify the encoder graph can be trained')
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]

    all_jobs = jobs()
    done = existing_done()
    todo = [j for j in all_jobs if job_key(j) not in done]
    reused = [j for j in all_jobs if job_key(j) in done]
    print('Total tasks %d; completed and reusable %d (%s); to run %d'
          % (len(all_jobs), len(reused), ", ".join(j["tag"] for j in reused), len(todo)), flush=True)
    if not todo:
        print('=== P3 remaining wrap-up: queue fully completed ===', flush=True)
        return

    queues = [[] for _ in gpus]
    for i, j in enumerate(todo):
        queues[i % len(gpus)].append(j)
    print('Queue: %s (%d runs in total)' % ({gpus[i]: len(queues[i]) for i in range(len(gpus))}, len(todo)), flush=True)
    if args.smoke:
        print('(--smoke mode: run only the 1st of each queue)', flush=True)
        queues = [q[:1] for q in queues]

    state, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(gpus[i], queues[i], state, lock, args.log_dir))
               for i in range(len(gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in state if r["rc"] == 0 and r["auroc"]]
    walls = [r["wall_s"] for r in ok]
    print('=== P3 remaining wrap-up finished: %d runs, %d succeeded / %d failed; median wall clock per run %.0f seconds ==='
          % (len(state), len(ok), len(state) - len(ok), sorted(walls)[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
