# P3 补两块（用户 2026-09-22 定夺）：
#   ① 列数对齐的 T1-raw：MLP + **5 列原始量**（与 M4 的 5 列一一对应），5 seed
#      —— 原 T1-raw 用了 7 列，与 T1-z 的 5 列不对等，导致"参照系本身值多少"不是严格控制变量的对比
#   ② F 组补到 5 seed（原 3 seed，F − M4 的区间下界 0.0060 未过 +0.01）
#
# **关键**：跳过键必须把 model 并进去。原驱动按 (数据集, 特征文件, 注入列, 残差, seed) 认账，
# 而这两块用的是**同一份 5 列原始量**、只是模型不同（MLP vs MECCH），不把 model 并进键就会互相误判成"已完成"。
# 键 = (dataset, 特征文件 basename, 注入列, model, seed)。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    print("总任务 %d；已完成可复用 %d；待跑 %d" % (len(all_jobs), len(reused), len(todo)), flush=True)
    for j in reused:
        print("  复用 %-16s <- %s" % (j["tag"], done[job_key(j)]), flush=True)
    if not todo:
        print("=== P3 补块：队列已全部完成 ===", flush=True)
        return

    queues = [[] for _ in gpus]
    for i, j in enumerate(todo):
        queues[i % len(gpus)].append(j)
    print("队列：%s" % {gpus[i]: [x["tag"] for x in queues[i]] for i in range(len(gpus))}, flush=True)

    state, lock = [], threading.Lock()
    threads = [threading.Thread(target=worker, args=(gpus[i], queues[i], state, lock, args.log_dir))
               for i in range(len(gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in state if r["rc"] == 0 and r["auroc"]]
    walls = sorted(r["wall_s"] for r in ok)
    print("=== P3 补块结束：%d 个 run，成功 %d / 失败 %d；单 run 墙钟中位 %.0f 秒 ==="
          % (len(state), len(ok), len(state) - len(ok), walls[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
