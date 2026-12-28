# P3/T3.3 F group: learnable reference frame (Learnable Reference Frame).
# Motivation: the main z is a fixed within-paper standardization (mean/std computed from the other reviews of the same paper and written into the npz).
# This module replaces the "fixed mean" with a baseline learned by attention over other reviews of the same paper, and the "fixed std" with a learnable scale.
# That is, out_i = (x_i - base_i) / softplus(scale), where base_i = Σ_{j∈same_paper, j≠i} α_ij · v(x_j).
# The only difference from group C (T1-raw / T1-z / M4) is the source of the reference frame; all other settings are identical, so that "whether the graph has a unique gain" can be judged.
#
# Protocol details:
# - Input is raw quantities (no within-paper standardization); --edge_feature_cols specifies how many raw columns are needed;
# - Same-paper determination comes from the graph's ("paper","has","review") edges (each review belongs to exactly one paper);
# - Papers with only one review follow the existing z convention: baseline recorded as 0 (no centering, scaled only by the learning scale);
# - Attention excludes self and masks padding positions.

import math

import torch as th
import torch.nn as nn


def group_padding(paper_of_review, n_papers):
    # Group the N reviews by their paper and return (padded, mask, rows, pos):
    # padded: (n_papers, max_len) node index of each review in its own slot (0 for empty slots)
    # mask : (n_papers, max_len) True for valid positions
    # rows : (N,) paper row index for each review
    # pos : (N,) column index of each review within its paper's row
    dev = paper_of_review.device
    n = int(paper_of_review.shape[0])
    counts = th.bincount(paper_of_review, minlength=n_papers)
    max_len = int(counts.max().item()) if n > 0 else 1
    max_len = max(max_len, 1)
    # torch 1.10 argsort has no stable parameter: combine (paper number, original index) into one key to force a stable sort
    key = paper_of_review * n + th.arange(n, device=dev)
    order = th.argsort(key)
    rows = th.repeat_interleave(th.arange(n_papers, device=dev), counts)
    starts = th.cumsum(counts, 0) - counts
    pos_sorted = th.arange(n, device=dev) - starts[paper_of_review[order]]
    padded = th.zeros(n_papers, max_len, dtype=th.long, device=dev)
    mask = th.zeros(n_papers, max_len, dtype=th.bool, device=dev)
    padded[rows, pos_sorted] = order
    mask[rows, pos_sorted] = True
    # Reverse lookup: each review -> (rows, pos)
    rows_of_review = paper_of_review
    pos_of_review = th.zeros(n, dtype=th.long, device=dev)
    pos_of_review[order] = pos_sorted
    return padded, mask, rows_of_review, pos_of_review


class LearnableRefFrame(nn.Module):
    # dim: number of raw quantity columns the reference frame processes (e.g. 5 raw columns)
    # init_scale: initial scale for each column (usually the within-paper standard deviation of that column). If given, initialize log_scale to
    # softplus^{-1}(scale), so the module starts near "standardize with the same-paper dispersion" instead of hard-starting at 0.69
    # -- raw values may differ by orders of magnitude in scale; a wrong scale initialization causes gradient explosion on the first step.
    def __init__(self, dim, hidden=32, dropout=0.0, init_scale=None):
        super().__init__()
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.q = nn.Linear(self.dim, self.hidden)
        self.k = nn.Linear(self.dim, self.hidden)
        self.v = nn.Linear(self.dim, self.dim)
        self.gate = nn.Linear(self.dim, self.dim)
        # v is initialized to identity: at the start the "baseline" is the weighted average of other reviews in the same paper (attention is initially near-uniform),
        # Not a random linear projection. Random projection carries a systematic offset: measured gap_q3_raw initial values have 98% of |out|>3,
        # Max 11.2, pooled std 2.43 across five columns versus 1.00 for fixed z, which turns the "reference source" comparison into an "input scale" comparison.
        with th.no_grad():
            self.v.weight.copy_(th.eye(self.dim))
            self.v.bias.zero_()
        if init_scale is None:
            init = th.zeros(self.dim)
        else:
            s = th.as_tensor(init_scale, dtype=th.float32).clamp_min(1e-2)
            init = th.log(th.expm1(s))          # inverse of softplus
        self.log_scale = nn.Parameter(init.clone())
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self._cache = None

    def prepare(self, paper_of_review, n_papers):
        # The graph structure is fixed; cache the group index to avoid recomputing it every epoch.
        self._cache = group_padding(paper_of_review, n_papers) + (n_papers,)
        return self

    def forward(self, x):
        # x: (N, dim) raw values, with N in the same review node order as when the graph was built
        if self._cache is None:
            raise RuntimeError('LearnableRefFrame requires prepare(paper_of_review, n_papers) first')
        padded, mask, rows, pos, n_papers = self._cache
        L = padded.shape[1]
        scale = th.nn.functional.softplus(self.log_scale) + 1e-3
        Xp = x[padded] * mask.unsqueeze(-1)             # (P, L, dim), padding slot position 0
        k = self.k(Xp)                                  # (P, L, h)
        v = self.v(Xp)                                  # (P, L, dim)
        qp = self.q(x)[padded]                          # (P, L, h)
        # Attention must be computed as "query slot × key slot": (P, L, L).
        # Writing it as (P, L) earlier was wrong: in the same paper, each review's "own slot" differs.
        # A single (P, L) self-mask would mask the slots of all reviews of the same paper together (caught by acceptance test 3).
        att = (qp.unsqueeze(2) * k.unsqueeze(1)).sum(-1) / math.sqrt(self.hidden)   # (P, L, L)
        NEG = -1e9
        ar = th.arange(L, device=x.device)
        key_bad = (~mask).unsqueeze(1).expand(-1, L, -1)                            # The key is padding
        self_bad = (ar.unsqueeze(0) == ar.unsqueeze(1)).unsqueeze(0).expand_as(att)  # The key is the query itself
        bad = key_bad | self_bad
        att = att.masked_fill(bad, NEG)
        query_ok = mask                                                 # The query slot itself must be valid.
        all_masked = (~query_ok.unsqueeze(-1) | bad).all(dim=-1)        # (P, L)
        att = th.softmax(att, dim=-1)
        # Single-review papers (no other review of the same paper to reference): baseline is 0 (no centering), consistent with the existing z rule
        att = th.where(all_masked.unsqueeze(-1), th.zeros_like(att), att)
        base = (att.unsqueeze(-1) * v.unsqueeze(1)).sum(dim=-2)          # (P, L, dim)
        base_i = base[rows, pos]                                        # (N, dim)
        centered = (x - self.drop(base_i)) / scale
        g = th.sigmoid(self.gate(x))
        out = centered * g + x * (1.0 - g)
        # Single-review papers have no same-paper reference: output 0 (consistent with the fixed-z rule "record 0 when there is only 1 review"),
        # Otherwise these samples would get the "raw quantity scaled by the global scale" for free, giving the F group an unfair advantage
        valid = (~all_masked[rows, pos]).to(out.dtype).unsqueeze(-1)
        return out * valid
