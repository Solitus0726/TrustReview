#!/usr/bin/env python3
# Dynamic shared-queue runner for the 40 original-dataset E10 baseline runs.
import argparse
import concurrent.futures
import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path


PY_E4 = "/opt/conda/envs/e4/bin/python"
PY_NEW = "/workspace/trustreview/E9/venv/bin/python"
E4_METHODS = {"fame", "dmgi", "gcn", "gat", "bphgnn", "mecch"}
NEW_METHODS = {"dcmgnn", "sbert"}


def write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/trustreview/src/trustreview/baselines/trainable/original")
    ap.add_argument("--jobs", default="/workspace/trustreview/src/trustreview/baselines/trainable/original/queue/e10_original_jobs.json")
    ap.add_argument("--code", default="/workspace/trustreview/src/trustreview/baselines/trainable/code")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    args = ap.parse_args()
    root = Path(args.root)
    code = Path(args.code)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    assert len(jobs) == 40
    graph_dir = root / "data" / "graphs" / "original_fixed"
    graph = graph_dir / "graph.bin"
    meta = graph_dir / "meta.json"
    graph_cache = root / "cache" / "E10_original_fixed_graph_5000.npz"
    sbert_cache = root / "cache" / "sbert_original_fixed_all-MiniLM-L6-v2_1110a243.npz"
    qdir = root / "queue"
    logs = root / "logs" / "original_fixed"
    qdir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    complete_path = qdir / "e10_original_complete.json"
    failed_path = qdir / "e10_original_failed.json"
    if complete_path.exists():
        print("E10_ORIGINAL_ALREADY_COMPLETE", flush=True)
        return
    if failed_path.exists():
        failed_path.unlink()
    start = time.time()
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)

    def run_dir(job):
        return root / "runs" / job["method"] / "original_fixed" / "original" / f"seed{job['seed']}"

    def command(job):
        m, s, rd = job["method"], int(job["seed"]), run_dir(job)
        if m in ("fame", "dmgi", "gcn", "gat"):
            return [PY_E4, str(code / "run_e10_baseline.py"), "--method", m, "--seed", str(s),
                    "--graph-dir", str(graph_dir), "--runs-root", str(root / "runs"),
                    "--device", "cuda:0", "--context", "original_fixed", "--protocol", "original"]
        if m == "bphgnn":
            return [PY_E4, str(code / "run_bphgnn.py"),
                    "--official-root", "/workspace/trustreview/src/trustreview/baselines/trainable/third_party/BPHGNN",
                    "--graph", str(graph), "--meta", str(meta), "--run-dir", str(rd),
                    "--seed", str(s), "--device", "cuda:0", "--epochs", "200", "--threads", "4"]
        if m == "mecch":
            return [PY_E4, str(code / "run_mecch.py"),
                    "--official-root", "/workspace/trustreview/src/trustreview/baselines/trainable/third_party/MECCH",
                    "--graph", str(graph), "--meta", str(meta), "--run-dir", str(rd),
                    "--seed", str(s), "--device", "cuda:0", "--epochs", "500",
                    "--patience", "50", "--threads", "4"]
        if m == "dcmgnn":
            return [PY_NEW, str(code / "run_dcmgnn.py"),
                    "--official-root", "/workspace/trustreview/src/trustreview/baselines/trainable/third_party/DCMGNN",
                    "--graph-cache", str(graph_cache), "--meta", str(meta), "--run-dir", str(rd),
                    "--seed", str(s), "--device", "cuda:0", "--epochs", "200", "--threads", "4"]
        if m == "sbert":
            return [PY_NEW, str(code / "run_sbert.py"),
                    "--run-dir", str(rd), "--seed", str(s), "--device", "cuda:0",
                    "--meta", str(meta), "--model", "/workspace/trustreview/src/trustreview/baselines/trainable/model_snapshots/all-MiniLM-L6-v2",
                    "--local-files-only", "--embedding-cache", str(sbert_cache), "--dataset", "original",
                    "--epochs", "50", "--patience", "8", "--threads", "4"]
        raise ValueError(m)

    def worker(worker_index, gpu):
        status = {"worker_index": worker_index, "gpu": gpu, "state": "running", "completed": 0, "current": None,
                  "elapsed_seconds": 0.0}
        sp = qdir / f"e10_original_status_worker{worker_index}.json"
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                status["state"] = "idle"
                status["current"] = None
                status["elapsed_seconds"] = round(time.time() - start, 1)
                write_json_atomic(sp, status)
                return {"gpu": gpu, "ok": True}
            rd = run_dir(job)
            result = rd / "result.json"
            complete = rd / "complete.json"
            status["current"] = job["job_id"]
            status["elapsed_seconds"] = round(time.time() - start, 1)
            write_json_atomic(sp, status)
            if result.exists() and complete.exists():
                print("E10_ORIGINAL_SKIP", job["job_id"], flush=True)
                status["completed"] += 1
                write_json_atomic(sp, status)
                continue
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("OMP_NUM_THREADS", "4")
            env.setdefault("MKL_NUM_THREADS", "4")
            env["PYTHONUNBUFFERED"] = "1"
            env["TQDM_DISABLE"] = "1"
            if job["method"] == "sbert":
                env["PYTHONPATH"] = "/workspace/trustreview/src/trustreview/baselines/trainable/pydeps:/workspace/trustreview/src/trustreview/baselines/trainable/third_party/sentence-transformers"
                env["HF_HUB_OFFLINE"] = "1"
            rd.mkdir(parents=True, exist_ok=True)
            log = logs / (job["job_id"] + ".log")
            cmd = command(job)
            print("E10_ORIGINAL_START", job["job_id"], "gpu", gpu, flush=True)
            t_job = time.time()
            with open(log, "a", encoding="utf-8") as f:
                f.write("\nCOMMAND " + " ".join(cmd) + "\n")
                f.flush()
                proc = subprocess.run(cmd, cwd=str(code), env=env, stdout=f, stderr=subprocess.STDOUT)
            ok = proc.returncode == 0 and result.exists() and complete.exists()
            if not ok:
                status["state"] = "failed"
                status["returncode"] = proc.returncode
                status["current"] = job["job_id"]
                status["elapsed_seconds"] = round(time.time() - start, 1)
                write_json_atomic(sp, status)
                print("E10_ORIGINAL_FAILED", job["job_id"], proc.returncode, flush=True)
                return {"gpu": gpu, "ok": False, "job": job["job_id"]}
            status["completed"] += 1
            status["last_job_seconds"] = round(time.time() - t_job, 1)
            status["elapsed_seconds"] = round(time.time() - start, 1)
            write_json_atomic(sp, status)
            print("E10_ORIGINAL_DONE", job["job_id"], "gpu", gpu,
                  "elapsed", round(time.time() - start, 1), "job_seconds", status["last_job_seconds"], flush=True)

    slots = [gpu for _ in range(args.workers_per_gpu) for gpu in (0, 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(slots))) as pool:
        futures = [pool.submit(worker, i, gpu) for i, gpu in enumerate(slots)]
        results = [f.result() for f in futures]
    if all(r["ok"] for r in results):
        write_json_atomic(complete_path, {"state": "complete", "total": len(jobs), "failed": [],
                                          "elapsed_seconds": round(time.time() - start, 1)})
        print("E10_ORIGINAL_QUEUE_FINISHED", flush=True)
    else:
        write_json_atomic(failed_path, {"state": "failed", "results": results,
                                        "elapsed_seconds": round(time.time() - start, 1)})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
