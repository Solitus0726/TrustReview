#!/usr/bin/env python3
# Sequential, resumable E11 queue. It never schedules shutdown.

import argparse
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
    ap.add_argument("--e11-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = Path(args.e11_root)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    qdir = root / "queue"
    logdir = root / "logs" / "queue"
    logdir.mkdir(parents=True, exist_ok=True)
    qdir.mkdir(parents=True, exist_ok=True)
    status_path = qdir / "e11_status.json"
    complete_path = qdir / "e11_complete.json"
    failed_path = qdir / "e11_failed.json"
    if complete_path.exists():
        print("E11_ALREADY_COMPLETE", flush=True)
        return
    if failed_path.exists():
        failed_path.unlink()
    started = time.time()
    done = skipped = 0
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("PYTHONUNBUFFERED", "1")
    for i, job in enumerate(jobs):
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        result = out_dir / "result.json"
        complete = out_dir / "complete.json"
        status = {"state": "running", "started_at_epoch": started, "total": len(jobs),
                  "index": i, "completed": done, "skipped": skipped,
                  "current_job": job["job_id"], "updated_at": time.time(),
                  "elapsed_seconds": round(time.time() - started, 1)}
        write_json_atomic(status_path, status)
        if result.exists() and complete.exists():
            skipped += 1
            state = out_dir / "state.pt"
            if state.exists():
                state.unlink()
            continue
        cmd = [
            sys.executable, str(root / "code" / "train_e11.py"),
            "--run-dir", str(out_dir), "--data-prefix", job["data_prefix"],
            "--dataset", job["dataset"], "--seed", str(job["seed"]),
            "--axis", str(job["axis"]), "--value", str(job["value"]),
            "--hidden-dim", str(job["hidden_dim"]), "--lr", str(job["lr"]),
            "--legacy-root", "/workspace/trustreview/src/trustreview/training/main_reference/legacy",
        ]
        if args.smoke:
            cmd += ["--smoke", "--n-epochs", "2"]
        log_path = logdir / f"{job['job_id']}.log"
        with open(log_path, "a", encoding="utf-8") as log:
            log.write("\n" + " ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.run(cmd, cwd=str(root / "code"), env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0 or not result.exists() or not complete.exists():
            status.update({"state": "failed", "returncode": proc.returncode,
                           "log": str(log_path), "updated_at": time.time(),
                           "elapsed_seconds": round(time.time() - started, 1)})
            write_json_atomic(status_path, status)
            write_json_atomic(failed_path, status)
            print("E11_FAILED", job["job_id"], "rc", proc.returncode, log_path, flush=True)
            raise SystemExit(1)
        state_path = out_dir / "state.pt"
        if state_path.exists():
            state_path.unlink()
        done += 1
        print("E11_DONE", i + 1, "/", len(jobs), job["job_id"],
              "elapsed", round(time.time() - started, 1), flush=True)
    status = {"state": "complete", "total": len(jobs), "completed": done, "skipped": skipped,
              "elapsed_seconds": round(time.time() - started, 1), "updated_at": time.time()}
    write_json_atomic(status_path, status)
    write_json_atomic(complete_path, status)
    print("E11_STAGE_COMPLETE", json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
