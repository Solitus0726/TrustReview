#!/usr/bin/env python3
# Concurrent, resumable runner for the original-review E11 jobs.
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/original")
    ap.add_argument("--jobs", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/original/queue/e11_original_jobs.json")
    ap.add_argument("--train-script", default="/workspace/trustreview/src/trustreview/analysis/sensitivity/code/train_e11.py")
    ap.add_argument("--legacy-root", default="/workspace/trustreview/src/trustreview/training/main_reference/legacy")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    root = Path(args.root)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    qdir = root / "queue"
    logdir = root / "logs" / "queue"
    logdir.mkdir(parents=True, exist_ok=True)
    qdir.mkdir(parents=True, exist_ok=True)
    status_path = qdir / "e11_original_pool_status.json"
    complete_path = qdir / "e11_original_complete.json"
    failed_path = qdir / "e11_original_failed.json"
    if complete_path.exists():
        print("E11_ORIGINAL_ALREADY_COMPLETE", flush=True)
        return
    if failed_path.exists():
        failed_path.unlink()
    started = time.time()
    done = sum((Path(j["out_dir"]) / "result.json").exists() and (Path(j["out_dir"]) / "complete.json").exists() for j in jobs)
    pending = [j for j in jobs if not ((Path(j["out_dir"]) / "result.json").exists() and (Path(j["out_dir"]) / "complete.json").exists())]
    print("E11_ORIGINAL_POOL", "total", len(jobs), "already_done", done, "pending", len(pending), "workers", args.workers, flush=True)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("PYTHONUNBUFFERED", "1")

    def run_one(job):
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, args.train_script,
            "--run-dir", str(out_dir), "--data-prefix", job["data_prefix"],
            "--dataset", job["dataset"], "--seed", str(job["seed"]),
            "--axis", str(job["axis"]), "--value", str(job["value"]),
            "--hidden-dim", str(job["hidden_dim"]), "--lr", str(job["lr"]),
            "--legacy-root", args.legacy_root,
        ]
        log_path = logdir / (job["job_id"] + ".log")
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n" + " ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.run(cmd, cwd=str(root / "code"), env=env, stdout=log, stderr=subprocess.STDOUT)
        ok = proc.returncode == 0 and (out_dir / "result.json").exists() and (out_dir / "complete.json").exists()
        if ok:
            state = out_dir / "state.pt"
            if state.exists():
                state.unlink()
        return job, proc.returncode, ok, log_path

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job for job in pending}
        for future in concurrent.futures.as_completed(futures):
            job, rc, ok, log_path = future.result()
            if ok:
                done += 1
                print("E11_ORIGINAL_DONE", done, "/", len(jobs), job["job_id"],
                      "elapsed", round(time.time() - started, 1), flush=True)
            else:
                failed.append({"job_id": job["job_id"], "returncode": rc, "log": str(log_path)})
                print("E11_ORIGINAL_FAILED", job["job_id"], rc, log_path, flush=True)
            status = {"state": "running" if not failed else "running_with_failures",
                      "total": len(jobs), "completed": done, "failed": len(failed),
                      "elapsed_seconds": round(time.time() - started, 1), "updated_at": time.time()}
            write_json_atomic(status_path, status)
    state = {"state": "complete" if not failed else "failed", "total": len(jobs),
             "completed": done, "failed": failed, "elapsed_seconds": round(time.time() - started, 1)}
    if failed:
        write_json_atomic(failed_path, state)
    else:
        write_json_atomic(complete_path, state)
        write_json_atomic(status_path, state)
    print("E11_ORIGINAL_POOL_FINISHED", json.dumps(state), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
