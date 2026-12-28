#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path


TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def schedule_poweroff(root, delay_seconds, reason):
    out = {"scheduled_at": now(), "delay_seconds": int(delay_seconds), "reason": reason,
           "unit": "trustreview-e8-poweroff-" + datetime.now(TZ).strftime("%Y%m%d%H%M%S")}
    cmd = ["systemd-run", "--unit", out["unit"], "--on-active", str(int(delay_seconds)),
           "/usr/sbin/shutdown", "-h", "now"]
    cp = subprocess.run(cmd, text=True, capture_output=True, timeout=20)
    out["returncode"] = cp.returncode
    out["stdout"] = cp.stdout.strip()
    out["stderr"] = cp.stderr.strip()
    atomic_json(Path(root) / "queue" / "poweroff_scheduled.json", out)
    print("POWEROFF_SCHEDULED", json.dumps(out, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/training/reviewcritique")
    ap.add_argument("--jobs", default="/workspace/trustreview/src/trustreview/training/reviewcritique/queue/jobs.json")
    ap.add_argument("--shutdown-delay", type=int, default=900)
    ap.add_argument("--no-shutdown", action="store_true")
    ap.add_argument("--max-jobs", type=int, default=0, help="For a pilot only; 0 means all jobs.")
    args = ap.parse_args()
    root = Path(args.root)
    qdir = root / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))["jobs"]
    complete_marker = qdir / "queue_complete.json"
    status_path = qdir / "queue_status.json"
    log_path = qdir / "queue_runner.log"
    if complete_marker.exists():
        print("QUEUE_ALREADY_COMPLETE", flush=True)
        return
    total = len(jobs) if not args.max_jobs else min(args.max_jobs, len(jobs))
    jobs = jobs[:total]
    queue_started = time.time()
    status = {"schema": 1, "state": "running", "started_at": now(), "pid": os.getpid(),
              "total_jobs": total, "done_jobs": 0, "current_job": None, "results": []}
    atomic_json(status_path, status)
    try:
        for i, job in enumerate(jobs):
            run_dir = Path(job["run_dir"])
            run_dir.mkdir(parents=True, exist_ok=True)
            if (run_dir / "complete.json").exists() and (run_dir / "result.json").exists():
                status["done_jobs"] = i + 1
                status["current_job"] = None
                atomic_json(status_path, status)
                print("SKIP_COMPLETE", i, job["job_id"], flush=True)
                continue
            status["current_job"] = job["job_id"]
            status["current_index"] = i
            atomic_json(status_path, status)
            cmd = [sys.executable, str(root / "code" / "train_e8_m4.py"),
                   "--run-dir", str(run_dir), "--data-prefix", job["data_prefix"],
                   "--dataset", job["dataset"], "--seed", str(job["seed"]),
                   "--n-epochs", str(job.get("n_epochs", 500)),
                   "--legacy-root", "/workspace/trustreview/src/trustreview/training/main_reference/legacy"]
            if job.get("smoke"):
                cmd.append("--smoke")
            with open(run_dir / "console.log", "a", encoding="utf-8") as logf:
                print("QUEUE_START", now(), job["job_id"], cmd, flush=True, file=logf)
                logf.flush()
                cp = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
            ok = cp.returncode == 0 and (run_dir / "complete.json").exists() and (run_dir / "result.json").exists()
            status["results"].append({"job_id": job["job_id"], "returncode": cp.returncode, "ok": ok,
                                      "finished_at": now()})
            if not ok:
                status["state"] = "failed"
                status["failed_job"] = job["job_id"]
                status["finished_at"] = now()
                atomic_json(status_path, status)
                atomic_json(qdir / "queue_failed.json", {"job_id": job["job_id"], "returncode": cp.returncode})
                if not args.no_shutdown:
                    schedule_poweroff(root, min(args.shutdown_delay, 600), "queue_failed")
                print("QUEUE_FAILED", job["job_id"], "rc", cp.returncode, flush=True)
                return 1
            status["done_jobs"] = i + 1
            status["current_job"] = None
            atomic_json(status_path, status)
            print("QUEUE_JOB_DONE", i + 1, "/", total, job["job_id"], flush=True)

        elapsed = round(time.time() - queue_started, 1)
        status["state"] = "completed"
        status["finished_at"] = now()
        status["elapsed_seconds"] = elapsed
        atomic_json(status_path, status)
        atomic_json(complete_marker, {"completed_at": now(), "jobs": total, "elapsed_seconds": elapsed,
                                      "shutdown_delay": None if args.no_shutdown else args.shutdown_delay})
        print("QUEUE_COMPLETE", total, elapsed, flush=True)
        if not args.no_shutdown:
            schedule_poweroff(root, args.shutdown_delay, "queue_completed")
        return 0
    except Exception as exc:
        status["state"] = "failed"
        status["error"] = repr(exc)
        status["finished_at"] = now()
        atomic_json(status_path, status)
        if not args.no_shutdown:
            schedule_poweroff(root, 600, "queue_exception")
        raise


if __name__ == "__main__":
    sys.exit(main())
