# P3 剩余收口跑批（T3.5 的编码器块与训练集比例块），口径与 hp_driver 一致：
#   主案配置 = 按论文分组划分 + `--residual true` + 主案五列 `z,gap_q1,halfsim_q1,gap_q3,halfsim_q3`
#             + `--edge_weight ones`，只变"节点文本特征来源"或"训练/验证/测试比例"。
#   编码器块：all-MiniLM-L6-v2 / bge-base / bge-large 三张图 × 3 seed = 9 run
#   划分块  ：60/20/20、70/15/15、80/10/10 三档 × 3 seed = 9 run
#             （70/15/15 就是主口径图 all_2type_paper，主表 M4 已有 seed 0-9，会被跳过逻辑自动复用）
#   跳过逻辑：扫描 saves/MECCH/<dataset>/*/run_args.json，(数据集, 边特征文件, 注入列, 残差, seed)
#             五元组相同且已有 result.txt 的 run 一律跳过 —— 重跑驱动不会白跑。
# 用法（服务器，工作目录 ~/trustreview/proj）：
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
# F 组（T3.3）：同样五列的**原始量**，交给可学习参照系（替代固定的论文内 z）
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
    # 已完成（有 result.txt 且轮数 >= MIN_EPOCHS）的 run 的五元组集合。
    # 轮数门槛用来排除冒烟/计时探针（patience 50 的真实 run 不可能少于 50 轮），
    # 否则一个 2 轮的探针会让对应 seed 被误判成"已完成"而永远不跑。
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
    ap.add_argument("--smoke", action="store_true", help="只跑 2 轮，验证编码器图能训练")
    args = ap.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]

    all_jobs = jobs()
    done = existing_done()
    todo = [j for j in all_jobs if job_key(j) not in done]
    reused = [j for j in all_jobs if job_key(j) in done]
    print("总任务 %d；已完成可复用 %d（%s）；待跑 %d"
          % (len(all_jobs), len(reused), ", ".join(j["tag"] for j in reused), len(todo)), flush=True)
    if not todo:
        print("=== P3 剩余收口：队列已全部完成 ===", flush=True)
        return

    queues = [[] for _ in gpus]
    for i, j in enumerate(todo):
        queues[i % len(gpus)].append(j)
    print("队列：%s（共 %d 个 run）" % ({gpus[i]: len(queues[i]) for i in range(len(gpus))}, len(todo)), flush=True)
    if args.smoke:
        print("（--smoke 模式：每个队列只跑第 1 个）", flush=True)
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
    print("=== P3 剩余收口结束：%d 个 run，成功 %d / 失败 %d；单 run 墙钟中位 %.0f 秒 ==="
          % (len(state), len(ok), len(state) - len(ok), sorted(walls)[len(walls) // 2] if walls else 0), flush=True)


if __name__ == "__main__":
    main()
