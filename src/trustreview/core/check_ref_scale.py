# Read-only: compare the scale of the F group initial-value output with the five M4 columns (to decide whether scale initialization is needed)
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


print("===== M4's five columns (within-paper z, fixed) =====")
g = load(M4)
x = g.nodes["review"].data["x"][:, -5:]
for j, name in enumerate(M4.split(",")):
    c = x[:, j]
    print('  %-14s std=%.4f  min=%+.3f  max=%+.3f  |x|>3 proportion %.3f%%'
          % (name, float(c.std()), float(c.min()), float(c.max()),
             100.0 * float((c.abs() > 3).float().mean())))

print()
print('===== Group F five-column raw quantities =====')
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
print('===== Group F initial-value output (current-scale initialization) =====')
for j, name in enumerate(RAW.split(",")):
    c = out[:, j]
    print('  %-14s std=%.4f  min=%+.3f  max=%+.3f  |x|>3 proportion %.3f%%'
          % (name, float(c.std()), float(c.min()), float(c.max()),
             100.0 * float((c.abs() > 3).float().mean())))
print('  five-column merged std=%.4f' % float(out.std()))
print()
print('comparison: M4 five-column pooled std=%.4f' % float(x.std()))

# Share of single-review papers (group F outputs 0 for these, consistent with the fixed-z setup; report the share)
src, dst = g2.edges(etype=("paper", "has", "review"))
por = np.zeros(g2.num_nodes("review"), dtype=np.int64)
por[dst.numpy()] = src.numpy()
cnt = np.bincount(por, minlength=g2.num_nodes("paper"))
print()
print('===== Distribution of review counts per paper (Group F has a reference frame only when >=2 reviews) =====')
print('  Papers %d; papers with only 1 review %d (%.2f%%); median %d; max %d'
      % (len(cnt), int((cnt == 1).sum()), 100.0 * float((cnt == 1).mean()),
         int(np.median(cnt)), int(cnt.max())))
n1 = int((cnt == 1).sum())
if n1:
    print('  Review rows involved in single-review papers: %d (%.2f%%)'
          % (int(cnt[cnt == 1].sum()), 100.0 * int(cnt[cnt == 1].sum()) / len(por)))

