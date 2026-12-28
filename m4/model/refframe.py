# P3/T3.3 F 组：可学习的参照系（Learnable Reference Frame）。
# 动机：主口径的 z 是**固定**的论文内标准化（均值/标准差由同篇其他评审算好后写死在 npz 里）。
# 本模块把"固定的均值"换成**对同篇其他评审做注意力学出来的基准**，把"固定的标准差"换成可学习的尺度，
# 即 out_i = (x_i - base_i) / softplus(scale)，其中 base_i = Σ_{j∈同篇, j≠i} α_ij · v(x_j)。
# 与 C 组（T1-raw / T1-z / M4）的差别只在参照系来源，其余配置一致 —— 这样"图有没有独有增益"才可判读。
#
# 口径细节：
#   - 输入是**原始量**（不带论文内标准化），由 --edge_feature_cols 指定需要几个 raw 列；
#   - 同篇判定来自图的 ("paper","has","review") 边（每条评审恰好属于一篇论文）；
#   - 只有一条评审的论文按既有 z 的口径处理：基准记 0（不中心化，只按学习尺度缩放）；
#   - 注意力排除自身，且对 padding 位置做掩码。

import math

import torch as th
import torch.nn as nn


def group_padding(paper_of_review, n_papers):
    # 把 N 条评审按所属论文分组，返回 (padded, mask, rows, pos)：
    #   padded: (n_papers, max_len) 每条评审在自己的槽位里的节点序号（空位为 0）
    #   mask  : (n_papers, max_len) 有效位为 True
    #   rows  : (N,) 每条评审对应的论文行号
    #   pos   : (N,) 每条评审在自己论文那一行里的列号
    dev = paper_of_review.device
    n = int(paper_of_review.shape[0])
    counts = th.bincount(paper_of_review, minlength=n_papers)
    max_len = int(counts.max().item()) if n > 0 else 1
    max_len = max(max_len, 1)
    # torch 1.10 的 argsort 没有 stable 参数：把 (论文号, 原序号) 合成一个键来强制稳定排序
    key = paper_of_review * n + th.arange(n, device=dev)
    order = th.argsort(key)
    rows = th.repeat_interleave(th.arange(n_papers, device=dev), counts)
    starts = th.cumsum(counts, 0) - counts
    pos_sorted = th.arange(n, device=dev) - starts[paper_of_review[order]]
    padded = th.zeros(n_papers, max_len, dtype=th.long, device=dev)
    mask = th.zeros(n_papers, max_len, dtype=th.bool, device=dev)
    padded[rows, pos_sorted] = order
    mask[rows, pos_sorted] = True
    # 反查：每条评审 -> (rows, pos)
    rows_of_review = paper_of_review
    pos_of_review = th.zeros(n, dtype=th.long, device=dev)
    pos_of_review[order] = pos_sorted
    return padded, mask, rows_of_review, pos_of_review


class LearnableRefFrame(nn.Module):
    # dim: 参照系要处理的原始量列数（例如 5 列 raw）
    # init_scale: 每列的初始尺度（一般传该列的论文内标准差）。给了就把 log_scale 初始化成
    #             softplus^{-1}(scale)，使模块起点近似"用同篇离散度做标准化"，而不是从 0.69 硬起步
    #             —— 原始量的量纲可能差几个数量级，尺度初始化错了第一步就会梯度爆炸。
    def __init__(self, dim, hidden=32, dropout=0.0, init_scale=None):
        super().__init__()
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.q = nn.Linear(self.dim, self.hidden)
        self.k = nn.Linear(self.dim, self.hidden)
        self.v = nn.Linear(self.dim, self.dim)
        self.gate = nn.Linear(self.dim, self.dim)
        # v 初始化成恒等：让"基准"在起点就是同篇其他评审的**加权平均**（注意力初始近均匀），
        # 而不是随机线性投影。随机投影会带系统性偏移——实测 gap_q3_raw 初值有 98% 的值 |out|>3、
        # 最大 11.2，五列合并 std 2.43 对固定 z 的 1.00，等于把"参照系来源"的对比污染成"输入尺度"的对比。
        with th.no_grad():
            self.v.weight.copy_(th.eye(self.dim))
            self.v.bias.zero_()
        if init_scale is None:
            init = th.zeros(self.dim)
        else:
            s = th.as_tensor(init_scale, dtype=th.float32).clamp_min(1e-2)
            init = th.log(th.expm1(s))          # softplus 的反函数
        self.log_scale = nn.Parameter(init.clone())
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self._cache = None

    def prepare(self, paper_of_review, n_papers):
        # 图结构固定，缓存分组索引避免每个 epoch 重算
        self._cache = group_padding(paper_of_review, n_papers) + (n_papers,)
        return self

    def forward(self, x):
        # x: (N, dim) 原始量，N 与建图时的评审节点顺序一致
        if self._cache is None:
            raise RuntimeError("LearnableRefFrame 需要先 prepare(paper_of_review, n_papers)")
        padded, mask, rows, pos, n_papers = self._cache
        L = padded.shape[1]
        scale = th.nn.functional.softplus(self.log_scale) + 1e-3
        Xp = x[padded] * mask.unsqueeze(-1)             # (P, L, dim)，padding 槽位置 0
        k = self.k(Xp)                                  # (P, L, h)
        v = self.v(Xp)                                  # (P, L, dim)
        qp = self.q(x)[padded]                          # (P, L, h)
        # 注意力必须按"查询槽位 × 键槽位"算：(P, L, L)。
        # 早先写成 (P, L) 是错的——同一篇论文里每条评审的"自身槽位"不同，
        # 用一张 (P, L) 的自掩码会把同篇所有评审的槽位一起屏蔽掉（验收测试 3 抓到）。
        att = (qp.unsqueeze(2) * k.unsqueeze(1)).sum(-1) / math.sqrt(self.hidden)   # (P, L, L)
        NEG = -1e9
        ar = th.arange(L, device=x.device)
        key_bad = (~mask).unsqueeze(1).expand(-1, L, -1)                            # 键是 padding
        self_bad = (ar.unsqueeze(0) == ar.unsqueeze(1)).unsqueeze(0).expand_as(att)  # 键就是查询自己
        bad = key_bad | self_bad
        att = att.masked_fill(bad, NEG)
        query_ok = mask                                                 # 查询槽位本身要有效
        all_masked = (~query_ok.unsqueeze(-1) | bad).all(dim=-1)        # (P, L)
        att = th.softmax(att, dim=-1)
        # 单评审论文（没有任何可参照的同篇评审）：基准记 0（不中心化），与既有 z 的口径一致
        att = th.where(all_masked.unsqueeze(-1), th.zeros_like(att), att)
        base = (att.unsqueeze(-1) * v.unsqueeze(1)).sum(dim=-2)          # (P, L, dim)
        base_i = base[rows, pos]                                        # (N, dim)
        centered = (x - self.drop(base_i)) / scale
        g = th.sigmoid(self.gate(x))
        out = centered * g + x * (1.0 - g)
        # 单评审论文没有任何同篇参照：输出记 0（与固定 z "只有 1 条评审时记 0" 的口径一致），
        # 否则这些样本会白拿到"按全局尺度缩放的原始量"，对 F 组形成不公平的优势
        valid = (~all_masked[rows, pos]).to(out.dtype).unsqueeze(-1)
        return out * valid
