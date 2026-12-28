import argparse
import json
import os
import pickle
import random
from datetime import datetime
from pathlib import Path

import dgl
import numpy as np
import torch as th

from experiment.node_classification import node_classification_minibatch, node_classification_fullbatch
from experiment.link_prediction import link_prediction_minibatch, link_prediction_fullbatch
from model.MECCH import MECCH, khopMECCH
from model.baselines.RGCN import RGCN
from model.baselines.HGT import HGT
from model.baselines.HAN import HAN, HAN_lp
from model.modules import LinkPrediction_minibatch, LinkPrediction_fullbatch
from utils import metapath2str, get_metapath_g, get_khop_g, load_data_nc, load_data_lp, \
    get_save_path, load_base_config, load_model_config


def set_seed(seed):
    # The edge-weight experiment must be reproducible: fix the RNG in python, numpy and torch together
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def str2bool(v):
    # Boolean switches also use SUPPRESS plus an explicit string, so argparse's store_true does not push False back into the config when the flag is not passed
    return str(v).strip().lower() in ("1", "true", "yes", "y")


def check_split_mode(dataset, split_by_paper):
    # The graph must use the same grouping definition as "grouped by paper"; otherwise a row-level split graph would be used as the main setting.
    meta_path = Path("./data") / dataset / "meta.json"
    if not meta_path.is_file():
        print('split check: {} does not exist, skipping (historical graphs have no meta.json)'.format(meta_path))
        return
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    mode = meta.get("split")
    if mode is None:
        print('split check: meta.json has no split field, skipping')
        return
    if split_by_paper and mode != "paper":
        raise ValueError('Requires grouping split by paper, but data/{}/meta.json has split={}'.format(dataset, mode))
    print('split check: meta.split={} (required {})'.format(mode, "paper" if split_by_paper else 'Unlimited'))


def write_provenance(dir_path, args):
    # Write a provenance record in each run directory: graph metadata and hash, weight cache hash and metadata, code commit, command line, dependency versions.
    # base.json/MECCH.json in the archive contain only config, not CLI switches or data source, so they alone cannot trace "which graph and which weights this run used".
    import hashlib
    import platform
    import subprocess
    import sys

    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    prov = {
        "argv": sys.argv,
        "cwd": str(Path.cwd()),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": th.__version__,
        "dgl": dgl.__version__,
    }
    try:
        prov["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                                     cwd=str(Path(__file__).resolve().parent)).decode().strip()
        prov["git_status_short"] = subprocess.check_output(["git", "status", "--short"], stderr=subprocess.DEVNULL,
                                                           cwd=str(Path(__file__).resolve().parent)).decode().strip()
    except Exception as exc:
        prov["git_commit"] = None
        prov["git_error"] = str(exc)

    graph_meta = Path("./data") / args.dataset / "meta.json"
    if graph_meta.is_file():
        gm = json.loads(graph_meta.read_text(encoding="utf-8"))
        # Keep only verifiable abstracts: the full meta has thousands of paper_ids / review_row_ids, and copying them per run would bloat the archive
        keep = ("script", "created_at", "git_commit", "csv", "csv_sha256", "paper_list", "paper_list_sha256",
                "split", "seed", "num_papers", "num_reviews", "num_edges", "ntypes", "etypes", "feature",
                "edge_weight", "split_sizes", "label_counts", "graph_sha256", "versions")
        prov["graph_meta_summary"] = {k: gm.get(k) for k in keep}
        prov["graph_meta_path"] = str(graph_meta)
        prov["graph_meta_sha256"] = sha256(graph_meta)
    else:
        prov["graph_meta_summary"] = None

    ew = getattr(args, "edge_weight", "ones")
    if ew not in (None, "none", "ones") and os.path.isfile(ew):
        prov["edge_weight_file"] = os.path.abspath(ew)
        prov["edge_weight_sha256"] = sha256(ew)
        try:
            z = np.load(ew, allow_pickle=False)
            if "meta_json" in z:
                prov["edge_weight_meta"] = json.loads(str(z["meta_json"]))
        except Exception as exc:
            prov["edge_weight_load_error"] = str(exc)
    ef = getattr(args, "edge_feature", "none")
    if ef not in (None, "none") and os.path.isfile(ef):
        prov["edge_feature_file"] = os.path.abspath(ef)
        prov["edge_feature_sha256"] = sha256(ef)
        prov["edge_feature_cols"] = getattr(args, "edge_feature_cols", "z")

    with (Path(dir_path) / "provenance.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        f.write("\n")
    return prov


def main_nc(args):
    check_split_mode(args.dataset, getattr(args, "split_by_paper", False))
    dir_path_list = []
    for _ in range(args.repeat):
        d = get_save_path(args, effective_config=vars(args))
        write_provenance(d, args)
        dir_path_list.append(d)

    test_macro_f1_list = []
    test_micro_f1_list = []
    for i in range(args.repeat):
        # Each repeat uses seed+i, ensuring the same seed is reproducible and different repeats do not overlap.
        base_seed = getattr(args, "seed", None)
        set_seed(None if base_seed is None else base_seed + i)
        # load data
        g, in_dim_dict, out_dim, train_nid_dict, val_nid_dict, test_nid_dict = load_data_nc(
            args.dataset, no_text=args.no_text, no_ewrite=args.no_ewrite, no_eabout=args.no_eabout,
            no_ereview=args.no_ereview, edge_weight=getattr(args, "edge_weight", "ones"),
            edge_feature=getattr(args, "edge_feature", "none"),
            edge_feature_cols=getattr(args, "edge_feature_cols", "z")
        )
        print("Loaded data from dataset: {}".format(args.dataset))
        # Group F (T3.3) needs the "review→paper" ownership on the metapath graph, but get_metapath_g rebuilds a graph from metapath edges,
        # The original ('paper','has','review') edge does not exist on that graph, so keep a copy of the original graph here.
        g_orig = g

        # check cuda
        use_cuda = args.gpu >= 0 and th.cuda.is_available()
        if use_cuda:
            args.device = th.device('cuda', args.gpu)
        else:
            args.device = th.device('cpu')

        # create model + model-specific data preprocessing
        if args.model == "MECCH":
            if args.ablation:
                g = get_khop_g(g, args)
                model = khopMECCH(
                    g,
                    in_dim_dict,
                    args.hidden_dim,
                    out_dim,
                    args.n_layers,
                    dropout=args.dropout,
                    residual=args.residual,
                    layer_norm=args.layer_norm
                )
            else:
                g, selected_metapaths = get_metapath_g(g, args)
                n_heads_list = [args.n_heads] * args.n_layers
                model = MECCH(
                    g,
                    selected_metapaths,
                    in_dim_dict,
                    args.hidden_dim,
                    out_dim,
                    args.n_layers,
                    n_heads_list,
                    dropout=args.dropout,
                    context_encoder=args.context_encoder,
                    use_v=args.use_v,
                    metapath_fusion=args.metapath_fusion,
                    residual=args.residual,
                    layer_norm=args.layer_norm
                )
            minibatch_flag = True
        elif args.model == "RGCN":
            assert args.n_layers >= 2
            model = RGCN(
                g,
                in_dim_dict,
                args.hidden_dim,
                out_dim,
                num_bases=-1,
                num_hidden_layers=args.n_layers - 2,
                dropout=args.dropout,
                use_self_loop=args.use_self_loop
            )
            minibatch_flag = False
        elif args.model == "HGT":
            model = HGT(
                g,
                in_dim_dict,
                args.hidden_dim,
                out_dim,
                args.n_layers,
                args.n_heads
            )
            minibatch_flag = False
        elif args.model == "HAN":
            # assume the target node type has attributes
            assert args.hidden_dim % args.n_heads == 0
            target_ntype = list(g.ndata["y"].keys())[0]
            n_heads_list = [args.n_heads] * args.n_layers
            model = HAN(
                args.metapaths,
                target_ntype,
                in_dim_dict[target_ntype],
                args.hidden_dim // args.n_heads,
                out_dim,
                num_heads=n_heads_list,
                dropout=args.dropout
            )
            minibatch_flag = False
        else:
            raise NotImplementedError

        if minibatch_flag:
            # Group F (T3.3): pass the "review→paper" ownership from the original graph and the paper count to the model,
            # Because the training function receives a metapath graph (no paper-has-review edge)
            if getattr(args, "learnable_ref_dim", 0) > 0:
                # The metapath graph is rebuilt with dgl.heterograph(graph_data, num_nodes), with num_nodes copied from the original graph,
                # Therefore review/paper node ids match the original graph, so membership can be used directly. This assertion is a fallback.
                assert g.num_nodes("review") == g_orig.num_nodes("review"), 'The meta-path graph changed the number of review nodes'
                assert g.num_nodes("paper") == g_orig.num_nodes("paper"), 'The meta-path graph changed the number of paper nodes'
                _s, _d = g_orig.edges(etype=("paper", "has", "review"))
                _por = th.zeros(g_orig.num_nodes("review"), dtype=th.long)
                _por[_d.detach().cpu()] = _s.detach().cpu()
                model.refframe_info = (_por, int(g_orig.num_nodes("paper")))
                print('learnable reference frame: ownership relations are carried with the model (reviews %d / papers %d)'
                      % (int(_por.shape[0]), int(g_orig.num_nodes("paper"))))
            test_macro_f1, test_micro_f1 = node_classification_minibatch(model, g, train_nid_dict, val_nid_dict,
                                                                         test_nid_dict, dir_path_list[i], args)
        else:
            test_macro_f1, test_micro_f1 = node_classification_fullbatch(model, g, train_nid_dict, val_nid_dict,
                                                                         test_nid_dict, dir_path_list[i], args)
        test_macro_f1_list.append(test_macro_f1)
        test_micro_f1_list.append(test_micro_f1)

    print("--------------------------------")
    if args.repeat > 1:
        print("Macro-F1_MEAN\tMacro-F1_STDEV\tMicro-F1_MEAN\tMicro-F1_STDEV")
        print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(np.mean(test_macro_f1_list), np.std(test_macro_f1_list, ddof=0),
                                                      np.mean(test_micro_f1_list), np.std(test_micro_f1_list, ddof=0)))
    else:
        print("args.repeat <= 1, not calculating the average and the standard deviation of scores")


def main_lp(args):
    dir_path_list = []
    for _ in range(args.repeat):
        dir_path_list.append(get_save_path(args))

    test_auroc_list = []
    test_ap_list = []
    for i in range(args.repeat):
        # load data
        (g_train, g_val, g_test), in_dim_dict, (train_eid_dict, val_eid_dict, test_eid_dict), (
            val_neg_uv, test_neg_uv) = load_data_lp(args.dataset)
        print("Loaded data from dataset: {}".format(args.dataset))

        # check cuda
        use_cuda = args.gpu >= 0 and th.cuda.is_available()
        if use_cuda:
            args.device = th.device('cuda', args.gpu)
        else:
            args.device = th.device('cpu')

        target_etype = list(train_eid_dict.keys())[0]
        # create model + model-specific preprocessing
        if args.model == 'MECCH':
            if args.ablation:
                # Note: here we assume there is only one edge type between users and items
                train_eid_dict = {(g_train.to_canonical_etype(k)[0], '1-hop', g_train.to_canonical_etype(k)[2]): v for
                                  k, v in train_eid_dict.items()}
                val_eid_dict = {(g_val.to_canonical_etype(k)[0], '1-hop', g_val.to_canonical_etype(k)[2]): v for k, v
                                in val_eid_dict.items()}
                test_eid_dict = {(g_test.to_canonical_etype(k)[0], '1-hop', g_test.to_canonical_etype(k)[2]): v for k, v
                                 in test_eid_dict.items()}
                target_etype = list(train_eid_dict.keys())[0]

                g_train = get_khop_g(g_train, args)
                g_val = get_khop_g(g_val, args)
                g_test = get_khop_g(g_test, args)
                model = khopMECCH(
                    g_train,
                    in_dim_dict,
                    args.hidden_dim,
                    args.hidden_dim,
                    args.n_layers,
                    dropout=args.dropout,
                    residual=args.residual,
                    layer_norm=args.layer_norm
                )
            else:
                train_eid_dict = {metapath2str([g_train.to_canonical_etype(k)]): v for k, v in train_eid_dict.items()}
                val_eid_dict = {metapath2str([g_val.to_canonical_etype(k)]): v for k, v in val_eid_dict.items()}
                test_eid_dict = {metapath2str([g_test.to_canonical_etype(k)]): v for k, v in test_eid_dict.items()}
                target_etype = list(train_eid_dict.keys())[0]

                # cache metapath_g
                load_path = Path('./data') / args.dataset / 'metapath_g-max_mp={}'.format(args.max_mp_length)
                if load_path.is_dir():
                    g_list, _ = dgl.load_graphs(str(load_path / 'graph.bin'))
                    g_train, g_val, g_test = g_list
                    with open(load_path / 'selected_metapaths.pkl', 'rb') as in_file:
                        selected_metapaths = pickle.load(in_file)
                else:
                    g_train, _ = get_metapath_g(g_train, args)
                    g_val, _ = get_metapath_g(g_val, args)
                    g_test, selected_metapaths = get_metapath_g(g_test, args)
                    load_path.mkdir()
                    dgl.save_graphs(str(load_path / 'graph.bin'), [g_train, g_val, g_test])
                    with open(load_path / 'selected_metapaths.pkl', 'wb') as out_file:
                        pickle.dump(selected_metapaths, out_file)

                n_heads_list = [args.n_heads] * args.n_layers
                model = MECCH(
                    g_train,
                    selected_metapaths,
                    in_dim_dict,
                    args.hidden_dim,
                    args.hidden_dim,
                    args.n_layers,
                    n_heads_list,
                    dropout=args.dropout,
                    context_encoder=args.context_encoder,
                    use_v=args.use_v,
                    metapath_fusion=args.metapath_fusion,
                    residual=args.residual,
                    layer_norm=args.layer_norm
                )
            model_lp = LinkPrediction_minibatch(model, args.hidden_dim, target_etype)
            minibatch_flag = True
        elif args.model == 'RGCN':
            assert args.n_layers >= 2
            model = RGCN(
                g_train,
                in_dim_dict,
                args.hidden_dim,
                args.hidden_dim,
                num_bases=-1,
                num_hidden_layers=args.n_layers - 2,
                dropout=args.dropout,
                use_self_loop=args.use_self_loop
            )
            if hasattr(args, 'batch_size'):
                model_lp = LinkPrediction_minibatch(model, args.hidden_dim, target_etype)
                minibatch_flag = True
            else:
                srctype, _, dsttype = g_train.to_canonical_etype(target_etype)
                model_lp = LinkPrediction_fullbatch(model, args.hidden_dim, srctype, dsttype)
                minibatch_flag = False
        elif args.model == 'HGT':
            model = HGT(
                g_train,
                in_dim_dict,
                args.hidden_dim,
                args.hidden_dim,
                args.n_layers,
                args.n_heads
            )
            if hasattr(args, 'batch_size'):
                model_lp = LinkPrediction_minibatch(model, args.hidden_dim, target_etype)
                minibatch_flag = True
            else:
                srctype, _, dsttype = g_train.to_canonical_etype(target_etype)
                model_lp = LinkPrediction_fullbatch(model, args.hidden_dim, srctype, dsttype)
                minibatch_flag = False
        elif args.model == 'HAN':
            # assume the target node type has attributes
            # Note: this HAN version from DGL conducts full-batch training with online metapath_reachable_graph,
            #       preprocessing needed for the PubMed dataset
            assert args.hidden_dim % args.n_heads == 0
            n_heads_list = [args.n_heads] * args.n_layers
            model_lp = HAN_lp(
                g_train,
                args.metapaths_u,
                args.metapaths_u[0][0][0],
                -1,
                args.metapaths_v,
                args.metapaths_v[0][0][0],
                -1,
                args.hidden_dim // args.n_heads,
                args.hidden_dim,
                num_heads=n_heads_list,
                dropout=args.dropout
            )
            minibatch_flag = False
        else:
            raise NotImplementedError

        if minibatch_flag:
            test_auroc, test_ap = link_prediction_minibatch(model_lp, g_train, g_val, g_test, train_eid_dict,
                                                            val_eid_dict, test_eid_dict, val_neg_uv, test_neg_uv,
                                                            dir_path_list[i], args)
        else:
            test_auroc, test_ap = link_prediction_fullbatch(model_lp, g_train, g_val, g_test, train_eid_dict,
                                                            val_eid_dict, test_eid_dict, val_neg_uv, test_neg_uv,
                                                            dir_path_list[i], args)
        test_auroc_list.append(test_auroc)
        test_ap_list.append(test_ap)

    print("--------------------------------")
    if args.repeat > 1:
        print("ROC-AUC_MEAN\tROC-AUC_STDEV\tPR-AUC_MEAN\tPR-AUC_STDEV")
        print("{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(np.mean(test_auroc_list), np.std(test_auroc_list, ddof=0),
                                                      np.mean(test_ap_list), np.std(test_ap_list, ddof=0)))
    else:
        print("args.repeat <= 1, not calculating the average and the standard deviation of scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("My HGNNs")
    parser.add_argument('--model', '-m', type=str, required=True, help='name of model')
    parser.add_argument('--dataset', '-d', type=str, required=True, help='name of dataset')
    parser.add_argument('--task', '-t', type=str, default='node_classification', help='type of task')
    parser.add_argument("--gpu", '-g', type=int, default=-1, help="which gpu to use, specify -1 to use CPU")
    parser.add_argument('--config', '-c', type=str, help='config file for model hyperparameters')
    parser.add_argument('--repeat', '-r', type=int, default=1, help='repeat the training and testing for N times')
    parser.add_argument('--context_encoder', type=str, choices=['mean', 'attention'], default=argparse.SUPPRESS,
                        help='override MECCH context encoder (mean= w/o attention)')
    parser.add_argument('--no_text', action='store_true', help='ablation: remove text features (use zeros)')
    parser.add_argument('--no_ewrite', action='store_true', help='ablation: remove reviewer-review relation (Ewrite)')
    parser.add_argument('--no_eabout', action='store_true', help='ablation: remove review-paper relation (Eabout)')
    parser.add_argument('--no_ereview', action='store_true', help='ablation: remove reviewer-paper relation (Ereview)')
    # New edge-weight experiment parameter: always SUPPRESS; when not passed it is not added to vars(args), which prevents None/False from being written back into the config at the source
    parser.add_argument('--seed', type=int, default=argparse.SUPPRESS, help='Random seed; when repeat>1, the i-th run uses seed+i')
    parser.add_argument('--edge_weight', type=str, default=argparse.SUPPRESS,
                        help="ones=force all 1s (W0); none=use the graph's own weights; anything else is treated as an npz path for edge_weight.py")
    parser.add_argument('--edge_feature', type=str, default=argparse.SUPPRESS,
                        help='none=do not add; anything else is treated as an npz path, and its score columns are concatenated onto the review node features')
    parser.add_argument('--edge_feature_cols', type=str, default=argparse.SUPPRESS,
                        help='npz key names to inject, comma-separated, default z; for multi-column injection e.g. "z,z_tail,z_halves"')
    parser.add_argument('--edge_tau', type=float, default=argparse.SUPPRESS,
                        help='softmax temperature, recorded only for checking against npz metadata (weights are computed in edge_weight.py)')
    parser.add_argument('--learnable_ref', type=str, default=argparse.SUPPRESS,
                        help='Group F (T3.3): when true, pass the **raw quantities** given by --edge_feature_cols to the learnable reference frame,'
                             'learn a normalization baseline by attention over other reviews of the same paper (replacing the fixed within-paper z);'
                             'false/default=off. Dimension is taken automatically from the number of columns')
    parser.add_argument('--learnable_ref_hidden', type=int, default=argparse.SUPPRESS,
                        help='Reference-frame attention hidden-layer width, default 32')
    parser.add_argument('--split_by_paper', action='store_true', default=argparse.SUPPRESS,
                        help='The split of the figure used in the assertion is grouped by paper (checked against data/<dataset>/meta.json)')
    parser.add_argument('--n_epochs', type=int, default=argparse.SUPPRESS, help='Override max epochs in config (for smoke test)')
    parser.add_argument('--patience', type=int, default=argparse.SUPPRESS, help='Override early stopping patience in config (for smoke test)')
    parser.add_argument('--max_mp_length', type=int, default=argparse.SUPPRESS,
                        help='Override metapath max length in config (for hop-count control variable probe; bipartite graphs require even)')
    # Override switches for hyperparameter search (all SUPPRESS; when not passed, the config is used unchanged, keeping the same definition as historical runs)
    parser.add_argument('--lr', type=float, default=argparse.SUPPRESS, help='Override learning rate')
    parser.add_argument('--hidden_dim', type=int, default=argparse.SUPPRESS, help='Override hidden dimension')
    parser.add_argument('--n_layers', type=int, default=argparse.SUPPRESS, help='Override number of layers')
    parser.add_argument('--dropout', type=float, default=argparse.SUPPRESS, help='Override dropout')
    parser.add_argument('--weight_decay', type=float, default=argparse.SUPPRESS, help='Override weight decay')
    parser.add_argument('--batch_size', type=int, default=argparse.SUPPRESS,
                        help='Override batch size (for hyperparameter grid; defaults to 128 in config)')
    parser.add_argument('--metapath_fusion', type=str, default=argparse.SUPPRESS,
                        choices=['conv', 'mean', 'weight', 'cat'], help='Override metapath fusion method')
    parser.add_argument('--residual', type=str2bool, default=argparse.SUPPRESS, help='Override residual switch')
    parser.add_argument('--layer_norm', type=str2bool, default=argparse.SUPPRESS, help='Override layer_norm switch')

    args = parser.parse_args()
    if args.config is None:
        args.config = "./configs/{}.json".format(args.model)

    configs = load_base_config()
    configs.update(load_model_config(args.config, args.dataset))
    # Allow CLI override for context encoder if provided
    if getattr(args, "context_encoder", None) is not None:
        configs['context_encoder'] = args.context_encoder
    configs.update(vars(args))
    args = argparse.Namespace(**configs)
    if not hasattr(args, "max_mp_length"):
      args.max_mp_length = 4
    # Switches suppressed by SUPPRESS are materialized here as explicit defaults, ensuring run_args.json always records them
    args.seed = getattr(args, "seed", None)
    args.edge_weight = getattr(args, "edge_weight", "ones")
    args.edge_feature = getattr(args, "edge_feature", "none")
    args.edge_tau = getattr(args, "edge_tau", 1.0)
    args.split_by_paper = getattr(args, "split_by_paper", False)
    # Group F (T3.3): with --learnable_ref true, the dimension handled by the reference frame is the number of injected columns
    # (columns must be raw quantities, e.g. s_raw,gap_q1_raw,...); written here as explicit values so run_args.json records them
    lr_flag = str(getattr(args, "learnable_ref", "false")).lower() in ("1", "true", "yes")
    args.learnable_ref = lr_flag
    args.learnable_ref_hidden = int(getattr(args, "learnable_ref_hidden", 32))
    if lr_flag:
        cols = [c.strip() for c in str(getattr(args, "edge_feature_cols", "")).split(",") if c.strip()]
        if not cols:
            raise SystemExit('--learnable_ref true requires both --edge_feature and --edge_feature_cols (raw quantity columns)')
        args.learnable_ref_dim = len(cols)
        print('learnable reference frame: enabled, processing %d columns of raw quantities: %s' % (len(cols), ",".join(cols)))
    else:
        args.learnable_ref_dim = 0

    print(args)

    if args.task == 'node_classification':
        main_nc(args)
    elif args.task == 'link_prediction':
        main_lp(args)
