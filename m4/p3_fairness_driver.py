# P3 公平性补强（用户 2026-09-22 批准，三项之二、之三）：
#   ① D 组换到**论文原配置的底座**（三类图 + **无残差**）重跑关系消融，各 3 seed = 9 run
#      —— 原来 D 组跑在"三类图 + 残差"上，与论文那套（三类图 + 无残差）不是同一底座，
#         拿它去反驳论文表 3 会被质疑"底座都不一样"
#   ② **patience 500 的稳健性检查**（各 1 seed）：三类图 + 残差、三类图 + 无残差各跑满 500 轮
#      —— 回答"三类图是不是没训够"。注意它改变的是**选点规则**，只能作稳健性检查单独报告，
#         不能替换 C/D 组表里的数（否则只给三类图臂放宽了选点机会，破坏与两类图臂的可比性）
#
# 跳过键必须包含 patience 与三个消融开关，否则这批会与已有的 M0|3t / M0|3t|nores 撞键。
# 键 = (dataset, feat, cols, model, residual, seed, patience, no_ewrite, no_eabout, no_ereview)
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
    # ① D 组换底座（三类图 + 无残差），三个关系消融各 3 seed
    for a in ABL:
        for seed in range(3):
            out.append({"tag": "D_nores_%s_s%d" % (a.replace("no_", ""), seed), "seed": seed,
                        "residual": "false", "patience": 50, "abl": [a], "kind": "abl"})
    # ② patience 500 的稳健性检查（各 1 seed）：残差开 / 关各一个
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
    print("总任务 %d；已完成可复用 %d；待跑 %d" % (len(all_jobs), len(reused), len(todo)), flush=True)
    for j in reused:
        print("  复用 %-22s <- %s" % (j["tag"], done[job_key(j)]), flush=True)
    if not todo:
        print("=== P3 公平性补强：队列已全部完成 ===", flush=True)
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
    print("=== P3 公平性补强结束：%d 个 run，成功 %d / 失败 %d；单 run 墙钟中位 %.0f 秒 ==="
          % (len(state), len(ok), len(state) - len(ok), walls[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
