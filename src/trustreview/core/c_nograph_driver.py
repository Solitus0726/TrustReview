# Remaining three cells of Group C batch: graph-free MLP (T0 / T1-raw / T1-z) + isomorphic GCN/GAT, 5 seeds each, 25 runs total.
# These runs are all small (MLP / full-graph forward pass), so run them on GPU 1 (idle, other people's tasks) to avoid competing with the two long queues for the three-class graphs.
# Usage (server, working dir ~/trustreview/proj):
#   nohup python -u c_nograph_driver.py --gpu 1 > ~/trustreview/logs/p3/nograph.log 2>&1 &
import json
import os
import subprocess
import time

PROJ = os.path.expanduser("~/trustreview/proj")
LOG = os.path.expanduser("~/trustreview/logs/p3")
GPU = 1
M4COLS = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"
# T1-raw uses unstandardized raw columns (plan §5.2: no graph + no within-paper standardization)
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
print('=== All finished: %d, %d failed ===' % (len(state), sum(1 for r in state if r["rc"] != 0)), flush=True)
