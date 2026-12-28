# P6 跑批驱动：12 个"侧别配置" × 共 76 个 run。
# 关键设计（服务器磁盘只剩 ~5.8 GB，而同分区其余 3.4 TB 是别人的、动不了）：
#   **建一张图 -> 跑完这张图的全部 run -> 点名删掉这张图 -> 建下一张**，
#   峰值只多占 1 张图（319 MB）而不是 17 张（5.7 GB）。图可确定性重建（约 20 秒），侧别 JSON 已入库。
# 安全性：
#   * 只删 `data/<本驱动自己建的名字>`，且名字必须以 `p6_` 开头（硬护栏），绝不动已有数据集；
#   * 每个 run 的完成与否从 `run_args.json` 认领，重复拉起不会白跑；
#   * 建图失败或任一 run 失败 -> 保留该图不删，便于事后查（宁可占空间也不丢证据）。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   setsid nohup python -u p6_driver.py --gpus 2,3 > ~/trustreview/logs/p6/driver.log 2>&1 &

import argparse
import glob
import json
import os
import shutil
import subprocess
import time
from datetime import datetime

PROJ = "/workspace/trustreview/proj"
R = "/workspace/trustreview/results"
CSV = "data/rebu_reviews/dataset0416_rebuttal.csv"
FEAT = "data/arm_weights/feat_all.npz"
M4COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
LOGDIR = "/workspace/trustreview/logs/p6"
INDEX = os.path.join(LOGDIR, "p6_run_index.jsonl")

ARMS = {
    "M0": {"feat": "none", "cols": ""},
    "M1": {"feat": FEAT, "cols": "z"},
    "M4": {"feat": FEAT, "cols": M4COLS},
}


def configs():
    out = []
    # ---- T6.1 分组 5 折：M0/M4 各 3 seed ----
    for k in range(5):
        out.append({"tag": "T61_fold%d" % k, "ds": "p6_t61_fold%d" % k,
                    "side": "%s/p6_sides/t61_fold%d.json" % (R, k),
                    "jobs": [(a, s) for a in ("M0", "M4") for s in range(3)]})
    # ---- T6.2 来源分组划分：M0/M4 各 3 seed ----
    out.append({"tag": "T62_source", "ds": "p6_t62_source",
                "side": "%s/p6_sides/t62_source_group.json" % R,
                "jobs": [(a, s) for a in ("M0", "M4") for s in range(3)]})
    # ---- T6.4 行级划分：M0/M1 各 10 seed（不用 side_json，用 --split row）----
    out.append({"tag": "T64_row", "ds": "p6_t64_row", "side": None, "row_split": True,
                "jobs": [(a, s) for a in ("M0", "M1") for s in range(10)]})
    # ---- T6.5 配对 OOF 两版：每折 2 臂 × 1 seed ----
    for ver in (1, 2):
        for k in range(5):
            out.append({"tag": "T65_v%d_fold%d" % (ver, k), "ds": "p6_t65_v%d_fold%d" % (ver, k),
                        "side": "%s/p6_sides/t65_v%d_fold%d.json" % (R, ver, k),
                        "jobs": [(a, 0) for a in ("M0", "M4")]})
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


def done_map(ds):
    # 从 run_args.json 认领已完成的 run：(臂, seed) -> 目录
    m = {}
    for d in sorted(glob.glob(os.path.join(PROJ, "saves/MECCH", ds, "*"))):
        ra, rp = os.path.join(d, "run_args.json"), os.path.join(d, "result.txt")
        if not (os.path.exists(ra) and os.path.exists(rp)):
            continue
        try:
            a = json.load(open(ra, encoding="utf-8"))
        except Exception:
            continue
        if int(a.get("n_epochs", 0) or 0) < 10:
            continue
        ef = os.path.basename(str(a.get("edge_feature") or "none"))
        cols = (a.get("edge_feature_cols") or "").strip()
        arm = None
        for name, spec in ARMS.items():
            if ef == os.path.basename(spec["feat"]) and cols == spec["cols"]:
                arm = name
        if arm is None:
            continue
        m[(arm, int(a.get("seed", -1)))] = d
    return m


def next_dir(ds, ds_root):
    n = 1
    while os.path.exists(os.path.join(ds_root, str(n))):
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--cleanup", type=int, default=1, help="跑完一张图后删掉它（1=删，0=保留）")
    ap.add_argument("--only", default="", help="只跑匹配这个前缀的配置（调试用）")
    args = ap.parse_args()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    os.makedirs(LOGDIR, exist_ok=True)
    os.chdir(PROJ)

    cfgs = configs()
    if args.only:
        cfgs = [c for c in cfgs if c["tag"].startswith(args.only)]
    print("P6：%d 个配置，共 %d 个 run；GPU %s；清理=%d"
          % (len(cfgs), sum(len(c["jobs"]) for c in cfgs), gpus, args.cleanup), flush=True)

    for cfg in cfgs:
        ds = cfg["ds"]
        if not ds.startswith("p6_"):
            raise SystemExit("护栏：拒绝操作非 p6_ 前缀的数据集 %s" % ds)
        gpath = os.path.join(PROJ, "data", ds)
        dm = done_map(ds)
        todo = [j for j in cfg["jobs"] if j not in dm]
        print("\n######## %s（%s）：已完成 %d，待跑 %d ########"
              % (cfg["tag"], ds, len(cfg["jobs"]) - len(todo), len(todo)), flush=True)
        if not os.path.isdir(gpath):
            cmd = ["python", "-u", "build_merged_graph.py", "--csv", CSV, "--dataset_name", ds,
                   "--split", "paper", "--seed", "0"]
            if cfg.get("row_split"):
                cmd = ["python", "-u", "build_merged_graph.py", "--csv", CSV, "--dataset_name", ds,
                       "--split", "row", "--seed", "0"]
            else:
                cmd += ["--side_json", cfg["side"]]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=PROJ, capture_output=True, text=True)
            print("  [build] rc=%d %.1f 秒" % (r.returncode, time.time() - t0), flush=True)
            if r.returncode != 0:
                print("  !! 建图失败，保留现场并跳过该配置\n%s\n%s" % (r.stdout[-1500:], r.stderr[-1500:]),
                      flush=True)
                continue
            for line in (r.stdout or "").strip().split("\n")[-3:]:
                print("    " + line, flush=True)
        if not todo:
            print("  该配置已完成", flush=True)
        # 按 GPU 轮转发车，每轮等全部结束
        ds_root = os.path.join(PROJ, "saves/MECCH", ds)
        os.makedirs(ds_root, exist_ok=True)

        def existing_dirs():
            return {p for p in glob.glob(os.path.join(ds_root, "*")) if os.path.isdir(p)}

        def confirm_dir(before, seed, proc, timeout=120.0):
            # main.py 的 get_save_path 是「iterdir 取 max+1 再 mkdir」，两个进程同时进来会撞号
            # （撞上会 FileExistsError 崩掉）。所以发车后**等它把目录建出来**再发下一个。
            waited = 0.0
            while waited < timeout:
                for nd in (existing_dirs() - before):
                    ra = os.path.join(nd, "run_args.json")
                    if not os.path.exists(ra):
                        continue
                    try:
                        a = json.load(open(ra, encoding="utf-8"))
                    except Exception:
                        continue
                    if int(a.get("seed", -1)) == seed:
                        return nd, waited
                if proc.poll() is not None:
                    return None, waited
                time.sleep(1.0)
                waited += 1.0
            return None, waited

        failed = 0
        for i in range(0, len(todo), len(gpus)):
            wave = todo[i:i + len(gpus)]
            procs = []
            for j, (arm, seed) in enumerate(wave):
                gpu = gpus[j]
                spec = ARMS[arm]
                cmd = ["python", "-u", "main.py", "-m", "MECCH", "-t", "node_classification",
                       "-d", ds, "-g", gpu, "--seed", str(seed),
                       "--n_epochs", str(args.epochs), "--patience", str(args.patience),
                       "--residual", "true"]
                # 行级划分的图**不能**带 --split_by_paper：main.py 的 check_split_mode 会直接拒绝
                # （"要求按论文分组划分，但 meta.split=row"）。这是项目自带的护栏，
                # 它在 T6.4 第一次跑时拦下了整配置 20 个 run 的失败——修的是我这里的传参，不是那个护栏。
                if not cfg.get("row_split"):
                    cmd += ["--split_by_paper"]
                if spec["feat"] != "none":
                    cmd += ["--edge_feature", spec["feat"], "--edge_feature_cols", spec["cols"]]
                logf = open(os.path.join(LOGDIR, "%s_%s_s%d.log" % (cfg["tag"], arm, seed)), "w")
                before = existing_dirs()
                t0 = time.time()
                p = subprocess.Popen(cmd, cwd=PROJ, stdout=logf, stderr=subprocess.STDOUT)
                dpath, waited = confirm_dir(before, seed, p)
                procs.append({"p": p, "arm": arm, "seed": seed, "gpu": gpu, "dirpath": dpath,
                              "log": logf, "t0": t0})
                print("  -> %s %s seed=%d GPU%s 目录 %s（%.0f 秒确认建出）"
                      % (cfg["tag"], arm, seed, gpu,
                         os.path.basename(dpath) if dpath else "**未确认**", waited), flush=True)
            for it in procs:
                it["p"].wait()
                it["log"].close()
                dpath = it["dirpath"]
                if dpath is None:
                    dpath = done_map(ds).get((it["arm"], it["seed"]))
                res = read_result(dpath) if dpath else {}
                rec = {"tag": "%s_%s_s%d" % (cfg["tag"], it["arm"], it["seed"]), "arm": it["arm"],
                       "seed": it["seed"], "gpu": it["gpu"], "dataset": ds,
                       "dir": dpath, "dir_num": os.path.basename(dpath) if dpath else None,
                       "rc": it["p"].returncode, "wall_s": round(time.time() - it["t0"], 1),
                       "acc": res.get("Acc"), "auroc": res.get("AUROC"),
                       "epochs": res.get("Epochs"), "finished_at": datetime.now().isoformat(timespec="seconds")}
                if it["p"].returncode != 0:
                    failed += 1
                with open(INDEX, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("  [done] %-22s rc=%d dir=%s wall=%.0fs acc=%s auroc=%s ep=%s"
                      % (rec["tag"], rec["rc"], rec["dir_num"], rec["wall_s"], rec["acc"],
                         rec["auroc"], rec["epochs"]), flush=True)
        # 只有全部成功才清理图；有失败就保留现场
        if args.cleanup and failed == 0 and done_map(ds).keys() >= {(a, s) for a, s in cfg["jobs"]}:
            if os.path.isdir(gpath):
                shutil.rmtree(gpath)
                print("  [cleanup] 已删 data/%s（该配置全部 run 成功）" % ds, flush=True)
        elif failed:
            print("  [cleanup] 有 %d 个 run 失败 -> **保留** data/%s 便于查证" % (failed, ds), flush=True)
        print("  剩余磁盘：%s" % subprocess.run(["df", "-h", "/home"], capture_output=True, text=True)
              .stdout.strip().split("\n")[-1], flush=True)

    print("\n############ P6 跑批结束 %s ############" % datetime.now().strftime("%F %T"), flush=True)


if __name__ == "__main__":
    main()
