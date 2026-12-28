# P3/T3.3 F 组可学习参照系的验收测试（不训练，纯数值核对）。
# 用法（服务器，工作目录 ~/trustreview/proj）：
#   python test_refframe.py --dataset all_2type_paper \
#       --edge_feature data/arm_weights/feat_all.npz \
#       --cols s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw
# 检六件事：
#   1 分组索引 group_padding 在不规则论文规模下正确（含空位、乱序输入）
#   2 只有一条评审的论文不出 NaN，且基准记 0
#   3 注意力确实排除了自身（两条评审的论文里，甲的基准只由乙决定）
#   4 在真实图上，模块输出与"独立手算"逐元素一致（这是接线对不对的关键）
#   5 模块参数能拿到梯度（挂到 model 上后 Adam(model.parameters()) 覆盖得到）
#   6 输出无 NaN/Inf，且确实改变了输入（不是恒等映射）

import argparse

import numpy as np
import torch as th

from model.refframe import LearnableRefFrame, group_padding

FAIL = []


def check(name, cond, detail=""):
    print("%s %s%s" % ("[通过]" if cond else "[失败]", name, ("  " + detail) if detail else ""))
    if not cond:
        FAIL.append(name)


def test_group_padding():
    # 论文 0..4，评审 0..10，故意乱序且规模不规则
    por = th.tensor([2, 0, 2, 4, 1, 4, 0, 2, 4, 3, 4])
    n_papers = 5
    padded, mask, rows, pos = group_padding(por, n_papers)
    ok = True
    for p in range(n_papers):
        want = sorted([i for i in range(len(por)) if int(por[i]) == p])
        slot = [int(padded[p, j]) for j in range(padded.shape[1]) if bool(mask[p, j])]
        if sorted(slot) != want:
            ok = False
    # 反查 rows/pos 必须自洽：padded[rows[i], pos[i]] == i
    ok = ok and all(int(padded[rows[i], pos[i]]) == i for i in range(len(por)))
    check("1 分组索引在不规则规模+乱序输入下正确", ok,
          "padded=%s" % (padded.shape,))


def test_singleton_and_self_exclusion():
    # 论文 0 只有 1 条评审（节点 0）；论文 1 有 2 条（节点 1、2）
    por = th.tensor([0, 1, 1])
    n_papers = 2
    th.manual_seed(0)
    rf = LearnableRefFrame(3, hidden=4)
    rf.prepare(por, n_papers)
    x = th.randn(3, 3)
    out = rf(x)
    check("2 单评审论文不出 NaN", bool(th.isfinite(out).all()))
    # 单评审论文没有同篇参照：输出必须整行为 0（与固定 z 的口径一致）
    check("2b 单评审论文输出记 0（与既有 z 口径一致）", bool(th.allclose(out[0], th.zeros_like(out[0]), atol=1e-6)),
          "max|out[0]|=%.2e" % float(out[0].abs().max()))
    # 手算节点 1（两条评审）：基准只能由节点 2 决定（自身被排除），且 v 初始为恒等 ⇒ 基准就是 x2
    scale = th.nn.functional.softplus(rf.log_scale) + 1e-3
    q1 = rf.q(x[1]); k2 = rf.k(x[2]); v2 = rf.v(x[2])
    att = th.softmax(th.stack([q1.dot(k2) / np.sqrt(4.0)]), dim=0)
    base1 = att[0] * v2
    check("3a v 初始为恒等（基准起点=同篇加权平均）", bool(th.allclose(v2, x[2], atol=1e-6)),
          "max|Δ|=%.2e" % float((v2 - x[2]).abs().max()))
    g1 = th.sigmoid(rf.gate(x))[1]
    want1 = ((x[1] - base1) / scale) * g1 + x[1] * (1 - g1)
    check("3 注意力排除自身（甲的基准只由乙决定）", bool(th.allclose(out[1], want1, atol=1e-6)),
          "max|Δ|=%.2e" % float((out[1] - want1).abs().max()))


def test_real_graph(args):
    import dgl
    import utils as RU                      # 项目根 utils.py：load_data_nc 在这里
    from experiment import utils as U       # experiment/utils.py：参照系接线在这里

    g, in_dim, out_dim, tr, va, te = RU.load_data_nc(
        args.dataset, no_text=False, no_ewrite=False, no_eabout=False, no_ereview=False,
        edge_weight="ones", edge_feature=args.edge_feature, edge_feature_cols=args.cols)
    k = len([c for c in args.cols.split(",") if c.strip()])
    print("    图：paper=%d review=%d；注入 %d 列 → review 特征 dim=%d"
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
    # 注意力是 (论文数, 最大同篇评审数, 最大同篇评审数)，先确认规模不会炸显存
    padded = rf._cache[0]
    P, L = int(padded.shape[0]), int(padded.shape[1])
    print("    注意力张量规模: %d 篇 x %d 槽 x %d 槽 = %.1f M 个浮点（约 %.0f MB）"
          % (P, L, L, P * L * L / 1e6, P * L * L * 4 / 1048576))
    check("0 注意力张量规模可接受（< 200 MB）", P * L * L * 4 / 1048576 < 200)
    out = rf(x_raw)
    check("6a 输出无 NaN/Inf", bool(th.isfinite(out).all()))
    nd = float((out - x_raw).abs().max())
    check("6b 确实改变了输入（不是恒等映射）", nd > 1e-4, "max|Δ|=%.4f" % nd)

    # 4. 独立手算：挑一篇有 >= 3 条评审的论文，逐条按定义重算
    src, dst = g.edges(etype=("paper", "has", "review"))
    por = th.zeros(g.num_nodes("review"), dtype=th.long)
    por[dst] = src
    counts = th.bincount(por, minlength=g.num_nodes("paper"))
    cand = [int(p) for p in th.argsort(counts, descending=True)[:20].tolist() if int(counts[p]) >= 3]
    if not cand:
        check("4 独立手算一致", False, "找不到 >=3 条评审的论文")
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
    check("4 真实图上与独立手算逐元素一致", d < 1e-5, "论文 %d 的 %d 条评审，max|Δ|=%.2e" % (p, len(idx), d))

    # 5. 梯度：把模块挂到一个小模型上，确认参数能拿到梯度
    for prm in rf.parameters():
        prm.grad = None
    rf(x_raw).sum().backward()
    got = {n: (p_.grad is not None and float(p_.grad.abs().sum()) > 0) for n, p_ in rf.named_parameters()}
    check("5 所有参数都能拿到梯度", all(got.values()),
          "缺梯度: %s" % ([n for n, v in got.items() if not v] or "无"))
    print("    尺度初始化后 softplus(log_scale)=%s" %
          ", ".join("%.4g" % float(v) for v in (th.nn.functional.softplus(rf.log_scale) + 1e-3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all_2type_paper")
    ap.add_argument("--edge_feature", default="data/arm_weights/feat_all.npz")
    ap.add_argument("--cols", default="s_raw,gap_q1_raw,halfsim_q1_raw,gap_q3_raw,halfsim_q3_raw")
    args = ap.parse_args()
    print("===== F 组参照系验收测试 =====")
    test_group_padding()
    test_singleton_and_self_exclusion()
    test_real_graph(args)
    print()
    if FAIL:
        print("===== 未通过 %d 项：%s =====" % (len(FAIL), FAIL))
        raise SystemExit(1)
    print("===== 六项全部通过 =====")


if __name__ == "__main__":
    main()
