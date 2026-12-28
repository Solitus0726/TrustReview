import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
import torch as th
import dgl


# --- Group F (T3.3) learnable reference frame wiring ---
# Why compute on the full graph: in the two-type graph there are no edges between reviewers, and a mini-batch block contains only the current batch's reviewers and their papers,
# Other reviews of the same paper are not in the block (two hops away). So each step computes a reference frame over all review features in the graph, then indexes the block by node id.
# The reference frame module is attached to the model (model.refframe), so Adam(model.parameters()) picks up its parameters automatically.

def attach_refframe(model, g, args):
    # Return the attached module; return None when it is not enabled
    k = int(getattr(args, "learnable_ref_dim", 0) or 0)
    if k <= 0:
        return None
    from model.refframe import LearnableRefFrame
    # "review→paper" attribution prefers the one carried by the model (computed by main.py on the original graph; the metapath graph has no such edge);
    # Only when absent does it fall back to computing from g on the fly (unit tests take this path).
    info = getattr(model, "refframe_info", None)
    if info is None:
        if ("paper", "has", "review") not in g.canonical_etypes:
            raise RuntimeError("The graph has no ('paper','has','review') edge, and the model does not carry refframe_info;"
                               'Group F needs the reviewer→paper attribution relation (the meta-path graph drops this edge)')
        s0, d0 = g.edges(etype=("paper", "has", "review"))
        por0 = th.zeros(g.num_nodes("review"), dtype=th.long)
        por0[d0.detach().cpu()] = s0.detach().cpu()
        info = (por0, int(g.num_nodes("paper")))
    por_cpu, n_papers = info
    # Scale initialization: use the within-paper standard deviation of each column's raw quantity (papers with at least 2 reviews in the same paper),
    # Makes the module start approximate "standardization by within-paper dispersion", comparable to the fixed-z convention and avoiding gradient explosion in the first step
    x_raw = g.nodes["review"].data["x"][:, -k:].detach().cpu().float()
    init_scale = th.ones(k)
    for j in range(k):
        col = x_raw[:, j]
        s = th.zeros(n_papers).scatter_add_(0, por_cpu, col)
        n = th.zeros(n_papers).scatter_add_(0, por_cpu, th.ones_like(col))
        s2 = th.zeros(n_papers).scatter_add_(0, por_cpu, col * col)
        ok = n >= 2
        if int(ok.sum()) == 0:
            init_scale[j] = float(col.std().clamp_min(1e-2))
            continue
        mu = (s[ok] / n[ok])
        var = (s2[ok] / n[ok] - mu * mu).clamp_min(0)
        init_scale[j] = float(th.sqrt(var).mean().clamp_min(1e-2))
    rf = LearnableRefFrame(k, hidden=int(getattr(args, "learnable_ref_hidden", 32)),
                           init_scale=init_scale).to(args.device)
    rf.prepare(por_cpu.to(args.device), n_papers)
    model.refframe = rf
    model.refframe_dim = k
    print('learnable reference frame: mounted dim=%d hidden=%d; %d papers / %d reviews' %
          (k, rf.hidden, n_papers, int(por_cpu.shape[0])))
    print('    scale initialization (mean of within-paper standard deviations): %s' % ", ".join("%.4g" % float(v) for v in init_scale))
    return rf


def apply_refframe_block(model, g, blocks, input_features):
    # mini-batch: replace the last k dimensions of review nodes in the block with the reference frame computed on the full graph
    k = int(getattr(model, "refframe_dim", 0) or 0)
    if k <= 0:
        return input_features
    x_full = g.nodes["review"].data["x"]
    norm = model.refframe(x_full[:, -k:])
    nid = blocks[0].srcdata[dgl.NID]["review"]
    feat = input_features["review"]
    input_features["review"] = th.cat([feat[:, :-k], norm[nid]], dim=1)
    return input_features


def apply_refframe_full(model, x_dict):
    # full-batch: directly replace the last k dimensions of the review features in the full graph (returns a new dict, does not write back to the graph)
    k = int(getattr(model, "refframe_dim", 0) or 0)
    if k <= 0:
        return x_dict
    out = dict(x_dict)
    if "review" in out:
        feat = out["review"]
        out["review"] = th.cat([feat[:, :-k], model.refframe(feat[:, -k:])], dim=1)
    return out


def classification_scores(y_true, logits, y_score=None):
    """
    Compatible helper for node classification.

    Old call sites in this repo often use:
        classification_scores(y_true, logits)

    Some variants use:
        classification_scores(y_true, y_pred, y_score)

    This function supports both.
    Returns: accuracy, auroc, macro_f1, micro_f1
    """
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    y_true = np.asarray(y_true)

    # If caller passes (y_true, y_pred, y_score) style, detect it:
    # - logits is actually y_pred (1D int labels)
    # - y_score provided (probabilities)
    if y_score is not None:
        y_pred = np.asarray(logits)
        y_score_arr = np.asarray(y_score)
    else:
        # Caller passes (y_true, logits) where logits shape is [N, C]
        logits_arr = np.asarray(logits)
        if logits_arr.ndim == 1:
            # If it's already a score/logit for positive class (binary)
            # Turn into pseudo-2class logits: [-s, s]
            s = logits_arr
            logits_arr = np.stack([-s, s], axis=1)

        # predicted labels
        y_pred = logits_arr.argmax(axis=1)

        # probability scores
        # stable softmax
        z = logits_arr - logits_arr.max(axis=1, keepdims=True)
        expz = np.exp(z)
        probs = expz / (expz.sum(axis=1, keepdims=True) + 1e-12)
        y_score_arr = probs

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    micro_f1 = f1_score(y_true, y_pred, average="micro")

    # AUROC: binary uses prob of class 1; multiclass uses ovr
    auroc = float("nan")
    try:
        if y_score_arr.ndim == 1:
            auroc = roc_auc_score(y_true, y_score_arr)
        else:
            n_classes = y_score_arr.shape[1]
            if n_classes == 2:
                auroc = roc_auc_score(y_true, y_score_arr[:, 1])
            else:
                auroc = roc_auc_score(y_true, y_score_arr, multi_class="ovr")
    except Exception:
        # e.g., only one class present in y_true for a split -> AUROC undefined
        auroc = float("nan")

    return acc, auroc, macro_f1, micro_f1


def binary_classification_scores(y_true, logits):
    """
    Binary classification helper.
    Returns: acc, f1 (positive class), auroc
    """
    y_true = np.asarray(y_true)
    logits_arr = np.asarray(logits)

    if logits_arr.ndim == 1:
        s = logits_arr
        logits_arr = np.stack([-s, s], axis=1)

    y_pred = logits_arr.argmax(axis=1)
    z = logits_arr - logits_arr.max(axis=1, keepdims=True)
    expz = np.exp(z)
    probs = expz / (expz.sum(axis=1, keepdims=True) + 1e-12)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="binary")

    auroc = float("nan")
    try:
        auroc = roc_auc_score(y_true, probs[:, 1])
    except Exception:
        auroc = float("nan")

    return acc, f1, auroc




def link_prediction_scores(pos_scores, neg_scores):
    y_true = np.concatenate((np.ones_like(pos_scores, dtype=np.int64), np.zeros_like(neg_scores, dtype=np.int64)),
                            axis=0)
    y_score = np.concatenate((pos_scores, neg_scores), axis=0)

    auroc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    return auroc, ap


class EarlyStopping:
    """Early stops the training if validation score/loss doesn't improve after a given patience."""

    def __init__(
            self,
            patience=10,
            delta=0,
            mode="score",
            save_path="checkpoint.pt",
            verbose=False,
    ):
        """
        Args:
            patience (int): How long to wait after last time validation score/loss improved.
                            Default: 10
            verbose (bool): If True, prints a message for each validation score/loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
        """
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.save_path = save_path
        self.verbose = verbose
        self.counter = 0
        self.best_score = -np.Inf
        self.early_stop = False

    def __call__(self, quantity, model):
        if self.mode == "score":
            score = quantity
        elif self.mode == "loss":
            score = -quantity
        else:
            raise NotImplementedError

        if score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.save_checkpoint(quantity, model)
            self.best_score = score
            self.counter = 0

    def save_checkpoint(self, quantity, model):
        """Saves model when validation score/loss improves."""
        if self.verbose:
            if self.mode == "score":
                print(
                    f"Validation score increased ({self.best_score:.6f} --> {quantity:.6f}).  Saving model ..."
                )
            elif self.mode == "loss":
                print(
                    f"Validation loss decreased ({-self.best_score:.6f} --> {quantity:.6f}).  Saving model ..."
                )
            else:
                raise NotImplementedError
        th.save(model.state_dict(), self.save_path)


class FixedNegSampler(dgl.dataloading.negative_sampler._BaseNegativeSampler):
    def __init__(self, eid2neg_uv):
        self.eid2neg_uv = eid2neg_uv

    def _generate(self, g, eids, canonical_etype):
        edges = th.tensor([self.eid2neg_uv[eid] for eid in eids.cpu().tolist()], dtype=g.idtype, device=g.device)
        return edges[:, 0], edges[:, 1]
