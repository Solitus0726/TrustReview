# P3/T3.3 F group acceptance test for the learnable reference frame (no training, numeric check only).
# Usage (server, working dir ~/trustreview/proj):
#   python test_refframe.py --dataset all_2type_paper \
#       --edge_feature data/arm_weights/feat_all.npz \
#       --cols s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw
# Check six things:
# 1 group index group_padding is correct for irregular paper sizes (including empty slots and out-of-order input)
# 2 Papers with only one review do not produce NaN, and the baseline is recorded as 0
# 3 Attention does exclude self (in a paper with two reviews, A's baseline is determined only by B)
# 4 On the real graph, module output matches the "independent hand calculation" element by element (this is the key check that the wiring is correct)
# 5 Module parameters receive gradients (once attached to the model, Adam(model.parameters()) covers them)
# 6. Output has no NaN/Inf and actually changes the input (not an identity mapping)

import argparse

import numpy as np
import torch as th

from model.refframe import LearnableRefFrame, group_padding

FAIL = []


def check(name, cond, detail=""):
    print("%s %s%s" % ('[passed]' if cond else '[failed]', name, ("  " + detail) if detail else ""))
    if not cond:
        FAIL.append(name)


def test_group_padding():
    # Papers 0..4, reviews 0..10, deliberately shuffled and irregular in size
    por = th.tensor([2, 0, 2, 4, 1, 4, 0, 2, 4, 3, 4])
    n_papers = 5
    padded, mask, rows, pos = group_padding(por, n_papers)
    ok = True
    for p in range(n_papers):
        want = sorted([i for i in range(len(por)) if int(por[i]) == p])
        slot = [int(padded[p, j]) for j in range(padded.shape[1]) if bool(mask[p, j])]
        if sorted(slot) != want:
            ok = False
    # The reverse lookup rows/pos must be self-consistent: padded[rows[i], pos[i]] == i
    ok = ok and all(int(padded[rows[i], pos[i]]) == i for i in range(len(por)))
    check('1 Grouping index is correct under irregular sizes + out-of-order input', ok,
          "padded=%s" % (padded.shape,))


def test_singleton_and_self_exclusion():
    # Paper 0 has 1 review (node 0); paper 1 has 2 (nodes 1, 2)
    por = th.tensor([0, 1, 1])
    n_papers = 2
    th.manual_seed(0)
    rf = LearnableRefFrame(3, hidden=4)
    rf.prepare(por, n_papers)
    x = th.randn(3, 3)
    out = rf(x)
    check('2 single-review papers do not produce NaN', bool(th.isfinite(out).all()))
    # Single-review papers have no same-paper reference: the output row must be all 0 (consistent with the fixed-z rule)
    check('2b single-review papers output 0 (consistent with the existing z convention)', bool(th.allclose(out[0], th.zeros_like(out[0]), atol=1e-6)),
          "max|out[0]|=%.2e" % float(out[0].abs().max()))
    # Hand calculation for node 1 (two reviews): the baseline can only be determined by node 2 (itself is excluded), and v is initially the identity ⇒ the baseline is x2
    scale = th.nn.functional.softplus(rf.log_scale) + 1e-3
    q1 = rf.q(x[1]); k2 = rf.k(x[2]); v2 = rf.v(x[2])
    att = th.softmax(th.stack([q1.dot(k2) / np.sqrt(4.0)]), dim=0)
    base1 = att[0] * v2
    check('3a v is initially identity (baseline starting point = weighted average within the same paper)', bool(th.allclose(v2, x[2], atol=1e-6)),
          "max|Δ|=%.2e" % float((v2 - x[2]).abs().max()))
    g1 = th.sigmoid(rf.gate(x))[1]
    want1 = ((x[1] - base1) / scale) * g1 + x[1] * (1 - g1)
    check("3 attention excludes self (A's baseline is determined only by B)", bool(th.allclose(out[1], want1, atol=1e-6)),
          "max|Δ|=%.2e" % float((out[1] - want1).abs().max()))


def test_real_graph(args):
    import dgl
    import utils as RU                      # Project root utils.py: load_data_nc is here
    from experiment import utils as U       # experiment/utils.py: the reference-frame wiring is here

    g, in_dim, out_dim, tr, va, te = RU.load_data_nc(
        args.dataset, no_text=False, no_ewrite=False, no_eabout=False, no_ereview=False,
        edge_weight="ones", edge_feature=args.edge_feature, edge_feature_cols=args.cols)
    k = len([c for c in args.cols.split(",") if c.strip()])
    print('    graph: paper=%d review=%d; injected %d columns → review feature dim=%d'
          % (g.num_nodes("paper"), g.num_nodes("review"), k, g.nodes["review"].data["x"].shape[1]))

    class _M(th.nn.Module):
        pass

    class _Args(object):
        learnable_ref_dim = k
        learnable_ref_hidden = 32
        device = th.device("cpu")

    model = _M()
    rf = U.attach_refframe(model, g, _Args())
    x_all = g.nodes["review"].data["x"]
    x_raw = x_all[:, -k:]
    # Attention is (number of papers, max reviews per paper, max reviews per paper); first confirm the size will not blow up GPU memory
    padded = rf._cache[0]
    P, L = int(padded.shape[0]), int(padded.shape[1])
    print('    attention tensor size: %d papers x %d slots x %d slots = %.1f M floats (about %.0f MB)'
          % (P, L, L, P * L * L / 1e6, P * L * L * 4 / 1048576))
    check('0 Attention tensor size is acceptable (< 200 MB)', P * L * L * 4 / 1048576 < 200)
    out = rf(x_raw)
    check('6a output has no NaN/Inf', bool(th.isfinite(out).all()))
    nd = float((out - x_raw).abs().max())
    check('6b actually changes the input (not an identity mapping)', nd > 1e-4, "max|Δ|=%.4f" % nd)

    # 4. Independent hand calculation: pick a paper with >= 3 reviews and recompute each one by definition
    src, dst = g.edges(etype=("paper", "has", "review"))
    por = th.zeros(g.num_nodes("review"), dtype=th.long)
    por[dst] = src
    counts = th.bincount(por, minlength=g.num_nodes("paper"))
    cand = [int(p) for p in th.argsort(counts, descending=True)[:20].tolist() if int(counts[p]) >= 3]
    if not cand:
        check('4 consistent with independent hand calculation', False, 'No papers with >=3 reviews found')
        return
    p = cand[0]
    idx = [i for i in range(len(por)) if int(por[i]) == p]
    xs = x_raw[idx]
    q = rf.q(xs)
    kk = rf.k(xs)
    vv = rf.v(xs)
    scale = th.nn.functional.softplus(rf.log_scale) + 1e-3
    gate = th.sigmoid(rf.gate(xs))
    manual = []
    for a in range(len(idx)):
        others = [b for b in range(len(idx)) if b != a]
        scores = th.stack([q[a].dot(kk[b]) / np.sqrt(float(rf.hidden)) for b in others])
        alpha = th.softmax(scores, dim=0)
        base = sum(alpha[t] * vv[others[t]] for t in range(len(others)))
        manual.append(((xs[a] - base) / scale) * gate[a] + xs[a] * (1 - gate[a]))
    manual = th.stack(manual)
    d = float((manual - out[idx]).abs().max())
    check('4 element-wise consistent with independent hand calculation on the real graph', d < 1e-5, "Paper %d's %d reviews, max|Δ|=%.2e" % (p, len(idx), d))

    # 5. Gradients: attach the module to a small model and confirm the parameters receive gradients
    for prm in rf.parameters():
        prm.grad = None
    rf(x_raw).sum().backward()
    got = {n: (p_.grad is not None and float(p_.grad.abs().sum()) > 0) for n, p_ in rf.named_parameters()}
    check('5 all parameters can get gradients', all(got.values()),
          'Missing gradient: %s' % ([n for n, v in got.items() if not v] or 'None'))
    print('    after scale initialization softplus(log_scale)=%s' %
          ", ".join("%.4g" % float(v) for v in (th.nn.functional.softplus(rf.log_scale) + 1e-3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--edge_feature", default="data/arm_weights/feat_all.npz")
    ap.add_argument("--cols", default="s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw")
    args = ap.parse_args()
    print('===== Group F reference-frame acceptance test =====')
    test_group_padding()
    test_singleton_and_self_exclusion()
    test_real_graph(args)
    print()
    if FAIL:
        print('===== %d items failed: %s =====' % (len(FAIL), FAIL))
        raise SystemExit(1)
    print('===== All six items passed =====')


if __name__ == "__main__":
    main()
