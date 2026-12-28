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
    # 边权实验要求可复现：python/numpy/torch 三处 RNG 一起固定
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def str2bool(v):
    # 布尔开关也用 SUPPRESS + 显式字符串，避免 argparse 的 store_true 在未传时把 False 压回配置
    return str(v).strip().lower() in ("1", "true", "yes", "y")


def check_split_mode(dataset, split_by_paper):
    # 图与"按论文分组划分"的口径必须一致，否则会拿行级划分的图当主口径跑
    meta_path = Path("./data") / dataset / "meta.json"
    if not meta_path.is_file():
        print("split check: {} 不存在，跳过（历史图没有 meta.json）".format(meta_path))
        return
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    mode = meta.get("split")
    if mode is None:
        print("split check: meta.json 无 split 字段，跳过")
        return
    if split_by_paper and mode != "paper":
        raise ValueError("要求按论文分组划分，但 data/{}/meta.json 的 split={}".format(dataset, mode))
    print("split check: meta.split={}（要求 {}）".format(mode, "paper" if split_by_paper else "不限"))


def write_provenance(dir_path, args):
    # 每个 run 目录里落一份溯源：所用图的元信息与哈希、权重缓存的哈希与元信息、代码提交、命令行、依赖版本。
    # 存档里的 base.json/MECCH.json 只含配置，不含 CLI 开关与数据来源，光靠它们无法回溯"这次跑的是哪份图、哪份权重"。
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
        # 只留可核对的摘要：完整 meta 里的 paper_ids / review_row_ids 上千条，逐 run 复制会把存档撑大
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
        # 每个 repeat 用 seed+i，保证同一 seed 可复现、不同 repeat 之间不重复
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
        # F 组（T3.3）要在元路径图上用"评审→论文"归属，但 get_metapath_g 会用元路径边重建一张图，
        # 原始 ('paper','has','review') 边在那张图上不存在。所以在这里留一份原始图。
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
            # F 组（T3.3）：把原始图上的"评审→论文"归属与论文数交给模型携带，
            # 因为训练函数拿到的是元路径图（没有 paper-has-review 边）
            if getattr(args, "learnable_ref_dim", 0) > 0:
                # 元路径图由 dgl.heterograph(graph_data, num_nodes) 重建，num_nodes 抄自原图，
                # 因此评审/论文的节点编号与原始图一致——归属关系可以直接用。这条断言是兜底。
                assert g.num_nodes("review") == g_orig.num_nodes("review"), "元路径图改变了评审节点数"
                assert g.num_nodes("paper") == g_orig.num_nodes("paper"), "元路径图改变了论文节点数"
                _s, _d = g_orig.edges(etype=("paper", "has", "review"))
                _por = th.zeros(g_orig.num_nodes("review"), dtype=th.long)
                _por[_d.detach().cpu()] = _s.detach().cpu()
                model.refframe_info = (_por, int(g_orig.num_nodes("paper")))
                print("learnable reference frame: 归属关系已随模型携带（评审 %d 条 / 论文 %d 篇）"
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
    # 边权实验新增参数：一律 SUPPRESS，未传入时不进 vars(args)，从根上避免把 None/False 压回配置
    parser.add_argument('--seed', type=int, default=argparse.SUPPRESS, help='随机种子；repeat>1 时第 i 次用 seed+i')
    parser.add_argument('--edge_weight', type=str, default=argparse.SUPPRESS,
                        help='ones=强制全 1（W0）；none=用图自带权重；其余当作 edge_weight.py 的 npz 路径')
    parser.add_argument('--edge_feature', type=str, default=argparse.SUPPRESS,
                        help='none=不加；其余当作 npz 路径，把其中的分数列拼到评审节点特征上')
    parser.add_argument('--edge_feature_cols', type=str, default=argparse.SUPPRESS,
                        help='要注入的 npz 键名，逗号分隔，默认 z；多列注入时例如 "z,z_tail,z_halves"')
    parser.add_argument('--edge_tau', type=float, default=argparse.SUPPRESS,
                        help='softmax 温度，仅作记录与 npz 元信息核对（权重在 edge_weight.py 里算）')
    parser.add_argument('--learnable_ref', type=str, default=argparse.SUPPRESS,
                        help='F 组（T3.3）：true 时把 --edge_feature_cols 给出的**原始量**交给可学习参照系，'
                             '对同篇其他评审做注意力学出归一化基准（替代固定的论文内 z）；'
                             'false/缺省=关闭。维度自动取列数')
    parser.add_argument('--learnable_ref_hidden', type=int, default=argparse.SUPPRESS,
                        help='参照系注意力隐层宽度，默认 32')
    parser.add_argument('--split_by_paper', action='store_true', default=argparse.SUPPRESS,
                        help='断言所用图的划分是按论文分组的（与 data/<dataset>/meta.json 核对）')
    parser.add_argument('--n_epochs', type=int, default=argparse.SUPPRESS, help='覆盖配置里的轮数上限（冒烟用）')
    parser.add_argument('--patience', type=int, default=argparse.SUPPRESS, help='覆盖配置里的早停耐心（冒烟用）')
    parser.add_argument('--max_mp_length', type=int, default=argparse.SUPPRESS,
                        help='覆盖配置里的元路径最大长度（跳数控制变量探针用；二部图要求偶数）')
    # 超参搜索用的覆盖开关（一律 SUPPRESS，未传时完全沿用配置，保证与历史 run 同口径）
    parser.add_argument('--lr', type=float, default=argparse.SUPPRESS, help='覆盖学习率')
    parser.add_argument('--hidden_dim', type=int, default=argparse.SUPPRESS, help='覆盖隐层维度')
    parser.add_argument('--n_layers', type=int, default=argparse.SUPPRESS, help='覆盖层数')
    parser.add_argument('--dropout', type=float, default=argparse.SUPPRESS, help='覆盖 dropout')
    parser.add_argument('--weight_decay', type=float, default=argparse.SUPPRESS, help='覆盖权重衰减')
    parser.add_argument('--batch_size', type=int, default=argparse.SUPPRESS,
                        help='覆盖批大小（超参数网格用；默认取配置里的 128）')
    parser.add_argument('--metapath_fusion', type=str, default=argparse.SUPPRESS,
                        choices=['conv', 'mean', 'weight', 'cat'], help='覆盖元路径融合方式')
    parser.add_argument('--residual', type=str2bool, default=argparse.SUPPRESS, help='覆盖残差开关')
    parser.add_argument('--layer_norm', type=str2bool, default=argparse.SUPPRESS, help='覆盖 layer_norm 开关')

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
    # SUPPRESS 过的开关在这里落地成显式默认值，保证 run_args.json 一定记录到它们
    args.seed = getattr(args, "seed", None)
    args.edge_weight = getattr(args, "edge_weight", "ones")
    args.edge_feature = getattr(args, "edge_feature", "none")
    args.edge_tau = getattr(args, "edge_tau", 1.0)
    args.split_by_paper = getattr(args, "split_by_paper", False)
    # F 组（T3.3）：--learnable_ref true 时，参照系处理的维度就是注入列的个数
    # （列必须是原始量，如 s_raw,gap_q1_raw,...）；这里落地成显式值，保证 run_args.json 记录到
    lr_flag = str(getattr(args, "learnable_ref", "false")).lower() in ("1", "true", "yes")
    args.learnable_ref = lr_flag
    args.learnable_ref_hidden = int(getattr(args, "learnable_ref_hidden", 32))
    if lr_flag:
        cols = [c.strip() for c in str(getattr(args, "edge_feature_cols", "")).split(",") if c.strip()]
        if not cols:
            raise SystemExit("--learnable_ref true 需要同时给出 --edge_feature 与 --edge_feature_cols（原始量列）")
        args.learnable_ref_dim = len(cols)
        print("learnable reference frame: 开启，处理 %d 列原始量：%s" % (len(cols), ",".join(cols)))
    else:
        args.learnable_ref_dim = 0

    print(args)

    if args.task == 'node_classification':
        main_nc(args)
    elif args.task == 'link_prediction':
        main_lp(args)
