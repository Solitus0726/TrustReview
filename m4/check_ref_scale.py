# 只读：比较 F 组初值输出与 M4 五列的尺度（判断是否需要调尺度初始化）
import os
import numpy as np
import torch as th
import dgl

import utils as RU
from experiment import utils as U

FEAT = "data/arm_weights/feat_all.npz"
RAW = "s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw"
M4 = "z,gap_q1,halfsim_q1,gap_q3,halfsim_q3"


def load(cols):
    g, _, _, tr, va, te = RU.load_data_nc("all_2type_paper", no_text=False, no_ewrite=False,
                                          no_eabout=False, no_ereview=False, edge_weight="ones",
                                          edge_feature=FEAT, edge_feature_cols=cols)
    return g


print("===== M4 的五列（固定论文内 z） =====")
g = load(M4)
x = g.nodes["review"].data["x"][:, -5:]
for j, name in enumerate(M4.split(",")):
    c = x[:, j]
    print("  %-14s std=%.4f  min=%+.3f  max=%+.3f  |x|>3 占比 %.3f%%"
          % (name, float(c.std()), float(c.min()), float(c.max()),
             100.0 * float((c.abs() > 3).float().mean())))

print()
print("===== F 组五列原始量 =====")
g2 = load(RAW)
xr = g2.nodes["review"].data["x"][:, -5:]
for j, name in enumerate(RAW.split(",")):
    c = xr[:, j]
    print("  %-14s std=%.4f  min=%+.3f  max=%+.3f" % (name, float(c.std()), float(c.min()), float(c.max())))


class A(object):
    learnable_ref_dim = 5
    learnable_ref_hidden = 32
    device = th.device("cpu")


class M(th.nn.Module):
    pass


m = M()
rf = U.attach_refframe(m, g2, A())
with th.no_grad():
    out = rf(xr)
print()
print("===== F 组初值输出（当前尺度初始化） =====")
for j, name in enumerate(RAW.split(",")):
    c = out[:, j]
    print("  %-14s std=%.4f  min=%+.3f  max=%+.3f  |x|>3 占比 %.3f%%"
          % (name, float(c.std()), float(c.min()), float(c.max()),
             100.0 * float((c.abs() > 3).float().mean())))
print("  五列合并 std=%.4f" % float(out.std()))
print()
print("对比：M4 五列合并 std=%.4f" % float(x.std()))

# 单评审论文占比（F 组对这些样本输出 0，与固定 z 口径一致；要报出占比）
src, dst = g2.edges(etype=("paper", "has", "review"))
por = np.zeros(g2.num_nodes("review"), dtype=np.int64)
por[dst.numpy()] = src.numpy()
cnt = np.bincount(por, minlength=g2.num_nodes("paper"))
print()
print("===== 同篇评审条数分布（F 组只在 >=2 条时有参照系） =====")
print("  论文 %d 篇；只有 1 条评审的 %d 篇（%.2f%%）；中位 %d；最大 %d"
      % (len(cnt), int((cnt == 1).sum()), 100.0 * float((cnt == 1).mean()),
         int(np.median(cnt)), int(cnt.max())))
n1 = int((cnt == 1).sum())
if n1:
    print("  单评审论文涉及的评审行数：%d（占 %.2f%%）"
          % (int(cnt[cnt == 1].sum()), 100.0 * int(cnt[cnt == 1].sum()) / len(por)))

