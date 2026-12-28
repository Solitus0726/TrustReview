# C 组剩下的三格跑批：无图 MLP（T0 / T1-raw / T1-z）+ 同构 GCN/GAT，各 5 seed，共 25 个 run。
# 这些 run 都很小（MLP/全图前向），放 GPU 1（他人任务空闲）跑，不挤占三类图那两个长队列。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   nohup python -u c_nograph_driver.py --gpu 1 > ~/trustreview/logs/p3/nograph.log 2>&1 &
import json
import os
import subprocess
import time

PROJ = os.path.expanduser("~/trustreview/proj")
LOG = os.path.expanduser("~/trustreview/logs/p3")
GPU = 1
M4COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
# T1-raw 用未标准化的原始列（方案 §5.2：无图 + 未做论文内标准化）
RAWCOLS = "s_raw,gap_raw,halfsim_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"
JOBS = []
for s in range(5):
    JOBS.append({"tag": "T0_s%d" % s, "cmd": ["python", "-u", "mlp_arm.py", "--dataset", "all_2type_paper",
                                              "--gpu", str(GPU), "--seed", str(s), "--arm", "T0"]})
    JOBS.append({"tag": "T1z_s%d" % s, "cmd": ["python", "-u", "mlp_arm.py", "--dataset", "all_2type_paper",
                                               "--gpu", str(GPU), "--seed", str(s), "--arm", "T1-z",
                                               "--feat", "data/arm_weights/feat_all.npz", "--cols", M4COLS]})
    JOBS.append({"tag": "T1raw_s%d" % s, "cmd": ["python", "-u", "mlp_arm.py", "--dataset", "all_2type_paper",
                                                 "--gpu", str(GPU), "--seed", str(s), "--arm", "T1-raw",
                                                 "--feat", "data/arm_weights/feat_all.npz", "--cols", RAWCOLS]})
    JOBS.append({"tag": "GCN_s%d" % s, "cmd": ["python", "-u", "homog_arm.py", "--dataset", "all_2type_paper",
                                               "--gpu", str(GPU), "--seed", str(s), "--arch", "GCN"]})
    JOBS.append({"tag": "GAT_s%d" % s, "cmd": ["python", "-u", "homog_arm.py", "--dataset", "all_2type_paper",
                                               "--gpu", str(GPU), "--seed", str(s), "--arch", "GAT"]})

os.makedirs(LOG, exist_ok=True)
state = []
for job in JOBS:
    t0 = time.time()
    with open(os.path.join(LOG, job["tag"] + ".log"), "w", encoding="utf-8") as fh:
        fh.write("CMD " + " ".join(job["cmd"]) + "\n")
        fh.flush()
        rc = subprocess.call(job["cmd"], cwd=PROJ, stdout=fh, stderr=subprocess.STDOUT)
    rec = {"tag": job["tag"], "rc": rc, "wall_s": round(time.time() - t0, 1),
           "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    state.append(rec)
    with open(os.path.join(LOG, "c_nograph_index.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[done] %-10s rc=%s wall=%.0fs" % (job["tag"], rc, rec["wall_s"]), flush=True)
print("=== 全部结束：%d 个，失败 %d ===" % (len(state), sum(1 for r in state if r["rc"] != 0)), flush=True)
