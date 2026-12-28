import os
import pickle
from collections import defaultdict
from pathlib import Path
import shutil
import json

import dgl
import numpy as np
import torch as th


class UnsupportedGraphError(ValueError):
    # Use this exception only for "unknown node type", so other ValueErrors (e.g. weight alignment failure) are not wrapped as "dataset not supported"
    pass


def load_score_npz(path):
    # cache produced by edge_weight.py: four arrays row_id/w/s/z plus meta_json metadata
    path = os.path.abspath(path)
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
    return z, meta


def _score_lookup(z, key):
    if "row_id" not in z or key not in z:
        raise ValueError('npz needs to contain the two arrays row_id and {}, actually has {}'.format(key, list(z.keys())))
    return dict(zip(z["row_id"].astype(np.int64).tolist(), z[key].astype(np.float32).tolist()))


def _review_scores_for_graph(g, path, key):
    z, meta = load_score_npz(path)
    ndata = g.nodes["review"].data
    if "row_id" not in ndata.keys():
        raise ValueError(
            'The graph has no row_id field for review nodes, so {} cannot be aligned to reviews; please rebuild with build_merged_graph.py'.format(path))
    row_id = ndata["row_id"]
    lookup = _score_lookup(z, key)
    missing = [int(r) for r in row_id.tolist() if int(r) not in lookup]
    if missing:
        raise ValueError('{} missing {} rows of {}, e.g. {}'.format(path, len(missing), key, missing[:5]))
    return th.tensor([lookup[int(r)] for r in row_id.tolist()], dtype=th.float32), meta


def _apply_edge_weight(g, edge_weight):
    # "none" keeps the graph's own weights (all 1 when unspecified); "ones" forces all 1 (W0 and the engineering control);
    # Treat the rest as npz paths and take w aligned by row_id. The paper-review direction is always 1 (experiment_plan.md §4.5).
    if edge_weight in (None, "none"):
        return g
    if edge_weight == "ones":
        w = th.ones(g.num_nodes("review"), dtype=th.float32)
        src = "ones"
    else:
        w, meta = _review_scores_for_graph(g, edge_weight, "w")
        src = "{} (tier={}, tau={})".format(edge_weight, meta.get("tier"), meta.get("tau"))
    etype = ("review", "about", "paper")
    if etype not in g.canonical_etypes:
        raise ValueError('The graph has no {} edge, so edge weights cannot be injected'.format(etype))
    # After an ablation removes a relation, that edge type may have no edges at all (e.g. --no_eabout for review→paper):
    # In this case no weights should be written (DGL raises "Expect number of features to match number of edges"),
    # It also does not affect training of other relations; just skip it. Under the evaluation rule this counts as "the relation has been removed", not an error.
    n_e = g.num_edges(etype)
    if n_e == 0:
        print('edge weight: skipping {} (this relation has been removed by ablation, 0 edges)'.format(etype))
        if ("paper", "has", "review") in g.canonical_etypes and g.num_edges(("paper", "has", "review")) > 0:
            g.edges[("paper", "has", "review")].data["w"] = th.ones(
                g.num_edges(("paper", "has", "review")), dtype=th.float32)
        return g
    if n_e != int(w.shape[0]):
        raise ValueError('Weight length {} does not match edge count {} of {}'.format(int(w.shape[0]), etype, n_e))
    g.edges[etype].data["w"] = w
    if ("paper", "has", "review") in g.canonical_etypes and g.num_edges(("paper", "has", "review")) > 0:
        g.edges[("paper", "has", "review")].data["w"] = th.ones(
            g.num_edges(("paper", "has", "review")), dtype=th.float32)
    print("edge weight: {} | mean {:.6f} std {:.6f} min {:.6f} max {:.6f}".format(
        src, float(w.mean()), float(w.std()), float(w.min()), float(w.max())))
    return g


def _apply_edge_feature(g, edge_feature, cols="z"):
    # --edge_feature <npz path>: concatenate several columns of the npz as extra features for review nodes (the scores-as-features path)
    # cols defaults to "z" (bit-for-bit identical to the old path); to inject multiple columns, pass comma-separated key names, e.g. "z,z_tail,z_halves"
    if edge_feature in (None, "none"):
        return g
    if isinstance(cols, str):
        cols = [c.strip() for c in cols.split(",") if c.strip()]
    if not cols:
        cols = ["z"]
    mats, metas = [], []
    for key in cols:
        col, meta = _review_scores_for_graph(g, edge_feature, key)
        mats.append(col.unsqueeze(-1))
        metas.append({"key": key, "mean": float(col.mean()), "std": float(col.std()),
                      "min": float(col.min()), "max": float(col.max())})
    block = th.cat(mats, dim=1) if len(mats) > 1 else mats[0]
    x = g.nodes["review"].data["x"]
    g.nodes["review"].data["x"] = th.cat([x, block], dim=1)
    print("edge feature: {}'s {} columns concatenated to review features, dim {} -> {}".format(
        edge_feature, "+".join(cols), x.shape[1], x.shape[1] + len(cols)))
    for m in metas:
        print("    {:<12} mean {:+.4f} std {:.4f} min {:+.4f} max {:+.4f}".format(
            m["key"], m["mean"], m["std"], m["min"], m["max"]))
    return g


def _remove_review_edges_for_ablation(g, no_ewrite=False, no_eabout=False, no_ereview=False):
    if no_ewrite:
        ewrite_etypes = [
            ('reviewer', 'writes', 'review'),
            ('review', 'written_by', 'reviewer'),
        ]
        for etype in ewrite_etypes:
            if etype in g.canonical_etypes:
                eids = g.edges(form='eid', etype=etype)
                g = dgl.remove_edges(g, eids, etype=etype)
    if no_eabout:
        eabout_etypes = [
            ('review', 'about', 'paper'),
            ('paper', 'has', 'review'),
        ]
        for etype in eabout_etypes:
            if etype in g.canonical_etypes:
                eids = g.edges(form='eid', etype=etype)
                g = dgl.remove_edges(g, eids, etype=etype)
    if no_ereview:
        ereview_etypes = [
            ('reviewer', 'reviews', 'paper'),
            ('paper', 'reviewed_by', 'reviewer'),
        ]
        for etype in ereview_etypes:
            if etype in g.canonical_etypes:
                eids = g.edges(form='eid', etype=etype)
                g = dgl.remove_edges(g, eids, etype=etype)
    return g


def _load_review_node_classification_data(load_path, no_text=False, no_ewrite=False, no_eabout=False, no_ereview=False,
                                          edge_weight="ones", edge_feature="none", edge_feature_cols="z"):
    glist, _ = dgl.load_graphs(str(load_path / "graph.bin"))
    g = glist[0]
    # Accepts both the two-node-type graph (after merging reviewers, the main structure for edge-weight experiments) and the three-node-type graph (historical structure)
    supported_ntypes = {"paper", "review", "reviewer"}
    if not {"paper", "review"}.issubset(set(g.ntypes)) or not set(g.ntypes).issubset(supported_ntypes):
        raise UnsupportedGraphError(
            "Expected node types {{'paper','review'}} or {{'paper','review','reviewer'}}, got {}".format(set(g.ntypes))
        )

    g = _remove_review_edges_for_ablation(
        g, no_ewrite=no_ewrite, no_eabout=no_eabout, no_ereview=no_ereview
    )

    if "feat" not in g.ndata:
        raise ValueError("Expected node feature field 'feat' for all node types.")
    x = g.ndata.pop("feat")

    review_data = g.nodes["review"].data
    for key in ("label", "train_mask", "val_mask", "test_mask"):
        if key not in review_data:
            raise ValueError("Expected review node field '{}' in graph.".format(key))

    y_review = review_data.pop("label")
    train_mask = review_data.pop("train_mask")
    val_mask = review_data.pop("val_mask")
    test_mask = review_data.pop("test_mask")

    # g.long() truncates float edge weights to integers; save the graph's own w first and restore it afterwards, so weights are not silently zeroed when --edge_weight none
    keep_w = {}
    for et in (("review", "about", "paper"), ("paper", "has", "review")):
        if et in g.canonical_etypes and "w" in g.edges[et].data.keys():
            keep_w[et] = g.edges[et].data["w"].float().clone()
    g = g.long()
    for et, w in keep_w.items():
        g.edges[et].data["w"] = w
    for ntype in g.ntypes:
        g.nodes[ntype].data["x"] = (th.zeros_like(x[ntype]) if no_text else x[ntype]).float()
    g.nodes["review"].data["y"] = y_review.long()

    # Edge weights and score features must be injected after g.long(), otherwise float weights get truncated to integers
    g = _apply_edge_weight(g, edge_weight)
    g = _apply_edge_feature(g, edge_feature, edge_feature_cols)

    in_dim_dict = {ntype: g.nodes[ntype].data["x"].shape[1] for ntype in g.ntypes}
    out_dim = int(g.nodes["review"].data["y"].max().item() + 1)

    train_nid_dict = {"review": train_mask.nonzero().flatten().long()}
    val_nid_dict = {"review": val_mask.nonzero().flatten().long()}
    test_nid_dict = {"review": test_mask.nonzero().flatten().long()}
    return g, in_dim_dict, out_dim, train_nid_dict, val_nid_dict, test_nid_dict


def load_base_config(path='./configs/base.json'):
    with open(path) as f:
        config = json.load(f)
        print('Base configs loaded.')
    return config


def load_model_config(path, dataset):
    with open(path) as f:
        config = json.load(f)
        print('Model configs loaded.')
    if dataset in config:
        config_out = config['default']
        config_out.update(config[dataset])
        print('{} dataset configs for this model loaded, override defaults.'.format(dataset))
        return config_out
    else:
        print('Model do not have hyperparameter configs for {} dataset, use defaults.'.format(dataset))
        return config['default']


def get_all_metapaths(g, min_length=1, max_length=4):
    etype_dict = {}
    for src, e, dst in g.canonical_etypes:
        if src in etype_dict:
            etype_dict[src].append((e, dst))
        else:
            etype_dict[src] = [(e, dst)]

    metapath_dict = {src: {i + 1: [] for i in range(max_length)} for src in etype_dict}
    for src in etype_dict:
        metapath_dict[src][1].extend([(src, e[0], e[1]) for e in etype_dict[src]])
        for i in range(1, max_length):
            metapath_dict[src][i + 1].extend(
                [mp + (e[0], e[1]) for mp in metapath_dict[src][i] for e in etype_dict[mp[-1]]])

    return {src: {length: metapath_dict[src][length] for length in metapath_dict[src] if length >= min_length} for src
            in metapath_dict}


def metapath_dict2list(metapath_dict):
    return [
        [mp[i - 1: i + 2] for i in range(1, len(mp), 2)]
        for src in metapath_dict
        for length in metapath_dict[src]
        for mp in metapath_dict[src][length]
    ]


join_token = "=>"


def metapath2str(metapath):
    metapath_str = "mp:" + join_token.join(metapath[0])
    for src_ntype, etype, dst_ntype in metapath[1:]:
        metapath_str += join_token + etype + join_token + dst_ntype
    return metapath_str


def review_to_paper_weights(g):
    # For the edge-weight experiment: w(r->p) for each review. If the graph has no feature for that edge, fall back to all 1s (equivalent to no weighting)
    etype = ("review", "about", "paper")
    if etype in g.canonical_etypes and "w" in g.edges[etype].data:
        w = g.edges[etype].data["w"].float()
        if w.dim() > 1:
            w = w.squeeze(-1)
        return w
    return th.ones(g.num_nodes("review"))


# Assume metapath_g already contains all the nodes
# Weight rule (experiment_plan.md §4.6 item 2): instance weight takes the edge weight of the instance's start; w(r->p) when the start is a review, 1 when the start is a paper.
# metapath_g only stores endpoints and cannot retrieve intermediate path nodes, so only the start point can be used.
def add_metapath_connection(g, metapath, metapath_g, add_reverse=False, w_rp=None, w_dict=None):
    if metapath_g is not None:
        graph_data = {e: metapath_g.edges(etype=e) for e in metapath_g.canonical_etypes}
    else:
        graph_data = {}
    if w_dict is None:
        w_dict = {}
    num_nodes = {n: g.num_nodes(n) for n in g.ntypes}

    new_g = dgl.metapath_reachable_graph(g, metapath)
    src_nodes = new_g.edges()[0]
    dst_nodes = new_g.edges()[1]
    canonical_etype = (new_g.srctypes[0], metapath2str(metapath), new_g.dsttypes[0])
    graph_data[canonical_etype] = (src_nodes, dst_nodes)
    if w_rp is not None:
        if new_g.srctypes[0] == "review":
            w_dict[canonical_etype] = w_rp[src_nodes]
        else:
            w_dict[canonical_etype] = th.ones(src_nodes.shape[0], dtype=th.float32)
    if add_reverse:
        src_nodes, dst_nodes = dst_nodes, src_nodes
        canonical_etype = (new_g.dsttypes[0], "mp:" + "rev:" + join_token.join(metapath), new_g.srctypes[0])
        graph_data[canonical_etype] = (src_nodes, dst_nodes)

    out_g = dgl.heterograph(graph_data, num_nodes)
    for etype, w in w_dict.items():
        if etype in out_g.canonical_etypes and out_g.num_edges(etype) == w.shape[0]:
            out_g.edges[etype].data["w"] = w
    return out_g


def select_metapaths(all_metapaths_list, length=4):
    # select only max-length metapath
    selected_metapaths = defaultdict(list)
    for mp in all_metapaths_list:
        if len(mp) == length:
            selected_metapaths[mp[-1][-1]].append(metapath2str(mp))
    return dict(selected_metapaths)


def get_metapath_g(g, args):
    # Generate the metapath neighbor graphs of all possible metapaths
    # and integrate them into one dgl.DGLGraph -- metapath_g
    all_metapaths_dict = get_all_metapaths(g, max_length=args.max_mp_length)
    all_metapaths_list = metapath_dict2list(all_metapaths_dict)
    w_rp = review_to_paper_weights(g)
    metapath_g = None
    w_dict = {}
    for mp in all_metapaths_list:
        metapath_g = add_metapath_connection(g, mp, metapath_g, w_rp=w_rp, w_dict=w_dict)
    # copy features and labels
    metapath_g.ndata["x"] = g.ndata["x"]
    metapath_g.ndata["y"] = g.ndata["y"]
    # select only max-length metapath
    selected_metapaths = select_metapaths(all_metapaths_list, length=args.max_mp_length)

    return metapath_g, selected_metapaths


def get_khop_g(g, args):
    homo_g = dgl.to_homogeneous(g)
    temp_homo_g = dgl.to_homogeneous(g)
    homo_g.edata[dgl.ETYPE][:] = 0
    homo_g.edata[dgl.EID] = th.arange(homo_g.num_edges())
    for k in range(2, args.max_mp_length + 1):
        edges = dgl.khop_graph(temp_homo_g, k).edges()
        etypes = th.full((edges[0].shape[0],), k - 1)
        eids = th.arange(edges[0].shape[0])
        homo_g.add_edges(edges[0], edges[1], {dgl.ETYPE: etypes, dgl.EID: eids})
    hetero_g = dgl.to_heterogeneous(homo_g, g.ntypes, ['{}-hop'.format(i + 1) for i in range(args.max_mp_length)])
    hetero_g.ndata['x'] = g.ndata['x']
    hetero_g.ndata['y'] = g.ndata['y']
    return hetero_g


def load_data_nc(dataset_name, prefix="./data", no_text=False, no_ewrite=False, no_eabout=False, no_ereview=False,
                 edge_weight="ones", edge_feature="none", edge_feature_cols="z"):
    if dataset_name == "imdb-gtn":
        # movie*, actor, director
        glist, _ = dgl.load_graphs(str(Path(prefix, dataset_name, "graph.bin")))
        # g = glist[0]
        g = glist[0]
        if no_ewrite:
            # Ablation: remove reviewer-review relations (Ewrite)
            # ('reviewer', 'writes', 'review') and ('review', 'written_by', 'reviewer')
            ewrite_etypes = [
                ('reviewer', 'writes', 'review'),
                ('review', 'written_by', 'reviewer'),
            ]
            for etype in ewrite_etypes:
                if etype in g.canonical_etypes:
                    eids = g.edges(form='eid', etype=etype)
                    # g = dgl.remove_edges(g, eids, etype=etype)
                    g = dgl.remove_edges(g, eids, etype=etype)
        if no_eabout:
            # Ablation: remove review-paper relations (Eabout)
            # ('review', 'about', 'paper') and ('paper', 'has', 'review')
            eabout_etypes = [
                ('review', 'about', 'paper'),
                ('paper', 'has', 'review'),
            ]
            for etype in eabout_etypes:
                if etype in g.canonical_etypes:
                    eids = g.edges(form='eid', etype=etype)
                    # g = dgl.remove_edges(g, eids, etype=etype)
                    g = dgl.remove_edges(g, eids, etype=etype)
        if no_ereview:
            # Ablation: remove reviewer-paper relations (Ereview)
            # ('reviewer', 'reviews', 'paper') and ('paper', 'reviewed_by', 'reviewer')
            ereview_etypes = [
                ('reviewer', 'reviews', 'paper'),
                ('paper', 'reviewed_by', 'reviewer'),
            ]
            for etype in ereview_etypes:
                if etype in g.canonical_etypes:
                    eids = g.edges(form='eid', etype=etype)
                    # g = dgl.remove_edges(g, eids, etype=etype)
                    g = dgl.remove_edges(g, eids, etype=etype)

        x = g.ndata.pop('h')
        y = g.ndata.pop('label')
        train_mask = g.ndata.pop('train_mask')
        val_mask = g.ndata.pop('valid_mask')
        test_mask = g.ndata.pop('test_mask')

        g = g.long()
        g.nodes['movie'].data['x'] = x['movie'].float()
        g.nodes['actor'].data['x'] = x['actor'].float()
        g.nodes['director'].data['x'] = x['director'].float()
        g.nodes['movie'].data['y'] = y['movie'].long()

        in_dim_dict = {
            "movie": x["movie"].shape[1],
            "actor": x["actor"].shape[1],
            "director": x["director"].shape[1],
        }
        out_dim = y["movie"].max().item() + 1

        train_nid_dict = {
            "movie": train_mask["movie"].nonzero().flatten().long()
        }
        val_nid_dict = {
            "movie": val_mask["movie"].nonzero().flatten().long()
        }
        test_nid_dict = {
            "movie": test_mask["movie"].nonzero().flatten().long()
        }
    elif dataset_name == 'acm-gtn':
        # paper*, author, subject
        glist, _ = dgl.load_graphs(str(Path(prefix, dataset_name, "graph.bin")))
        g = glist[0]

        x = g.ndata.pop('h')
        y = g.ndata.pop('label')
        train_mask = g.ndata.pop('train_mask')
        val_mask = g.ndata.pop('valid_mask')
        test_mask = g.ndata.pop('test_mask')
        g.ndata.pop('pspap_m2v_emb')
        g.ndata.pop('psp_m2v_emb')
        g.ndata.pop('pap_m2v_emb')

        g = g.long()
        g.nodes['paper'].data['x'] = x['paper'].float()
        g.nodes['author'].data['x'] = x['author'].float()
        g.nodes['subject'].data['x'] = x['subject'].float()
        g.nodes['paper'].data['y'] = y['paper'].long()

        in_dim_dict = {
            "paper": x["paper"].shape[1],
            "author": x["author"].shape[1],
            "subject": x["subject"].shape[1],
        }
        out_dim = y["paper"].max().item() + 1

        train_nid_dict = {
            "paper": train_mask["paper"].nonzero().flatten().long()
        }
        val_nid_dict = {
            "paper": val_mask["paper"].nonzero().flatten().long()
        }
        test_nid_dict = {
            "paper": test_mask["paper"].nonzero().flatten().long()
        }
    elif dataset_name == 'dblp-gtn':
        # paper, author*, conference
        dir_path = Path(prefix, dataset_name)
        edges = pickle.load(dir_path.joinpath("edges.pkl").open("rb"))
        labels = pickle.load(dir_path.joinpath("labels.pkl").open("rb"))
        node_features = pickle.load(
            dir_path.joinpath("node_features.pkl").open("rb"))

        num_nodes = edges[0].shape[0]
        node_type = np.zeros(num_nodes, dtype=int)
        node_type[:] = -1

        assert len(edges) == 4
        assert len(edges[0].nonzero()) == 2
        node_type[edges[0].nonzero()[0]] = 0
        node_type[edges[0].nonzero()[1]] = 1
        node_type[edges[1].nonzero()[0]] = 1
        node_type[edges[1].nonzero()[1]] = 0
        node_type[edges[2].nonzero()[0]] = 0
        node_type[edges[2].nonzero()[1]] = 2
        node_type[edges[3].nonzero()[0]] = 2
        node_type[edges[3].nonzero()[1]] = 0
        assert (node_type == -1).sum() == 0

        data_dict = {
            ('paper', 'paper-author', 'author'): edges[0][node_type == 0, :][:, node_type == 1].nonzero(),
            ('author', 'author-paper', 'paper'): edges[1][node_type == 1, :][:, node_type == 0].nonzero(),
            ('paper', 'paper-conference', 'conference'): edges[2][node_type == 0, :][:, node_type == 2].nonzero(),
            ('conference', 'conference-paper', 'paper'): edges[3][node_type == 2, :][:, node_type == 0].nonzero()
        }
        num_nodes_dict = {
            'paper': (node_type == 0).sum(),
            'author': (node_type == 1).sum(),
            'conference': (node_type == 2).sum()
        }
        g = dgl.heterograph(data_dict, num_nodes_dict, idtype=th.int64)

        train_nid_dict = {
            'author': th.from_numpy(np.array(labels[0])[:, 0]).long()
        }
        val_nid_dict = {
            'author': th.from_numpy(np.array(labels[1])[:, 0]).long()
        }
        test_nid_dict = {
            'author': th.from_numpy(np.array(labels[2])[:, 0]).long()
        }

        g.nodes['paper'].data['x'] = th.from_numpy(
            node_features[node_type == 0]).float()
        g.nodes['author'].data['x'] = th.from_numpy(
            node_features[node_type == 1]).float()
        g.nodes['conference'].data['x'] = th.from_numpy(
            node_features[node_type == 2]).float()

        y = np.zeros((g.num_nodes('author')), dtype=int)
        y[train_nid_dict['author'].numpy()] = np.array(labels[0])[:, 1]
        y[val_nid_dict['author'].numpy()] = np.array(labels[1])[:, 1]
        y[test_nid_dict['author'].numpy()] = np.array(labels[2])[:, 1]
        g.nodes['author'].data['y'] = th.from_numpy(y).long()

        in_dim_dict = {
            'paper': g.nodes['paper'].data['x'].shape[1],
            'author': g.nodes['author'].data['x'].shape[1],
            'conference': g.nodes['conference'].data['x'].shape[1]
        }
        out_dim = g.nodes['author'].data['y'].max().item() + 1
    
    else:
        load_path = Path(prefix, dataset_name)
        if (load_path / "graph.bin").is_file():
            try:
                return _load_review_node_classification_data(
                    load_path,
                    no_text=no_text,
                    no_ewrite=no_ewrite,
                    no_eabout=no_eabout,
                    no_ereview=no_ereview,
                    edge_weight=edge_weight,
                    edge_feature=edge_feature,
                    edge_feature_cols=edge_feature_cols,
                )
            except UnsupportedGraphError as exc:
                raise NotImplementedError(
                    "Dataset '{}' is not a supported node classification dataset.".format(dataset_name)
                ) from exc
        raise NotImplementedError

    return g, in_dim_dict, out_dim, train_nid_dict, val_nid_dict, test_nid_dict


def load_data_lp(dataset_name, prefix="./data"):
    if dataset_name == 'lastfm':
        load_path = Path(prefix, dataset_name)
        g_list, _ = dgl.load_graphs(str(load_path / 'graph.bin'))
        g_train, g_val, g_test = g_list
        train_val_test_idx = np.load(str(load_path / 'train_val_test_idx.npz'))
        train_eid_dict = {'user-artist': th.tensor(train_val_test_idx['train_idx'])}
        val_eid_dict = {'user-artist': th.tensor(train_val_test_idx['val_idx'])}
        test_eid_dict = {'user-artist': th.tensor(train_val_test_idx['test_idx'])}
        val_neg_uv = th.tensor(np.load(str(load_path / 'val_neg_user_artist.npy')))
        test_neg_uv = th.tensor(np.load(str(load_path / 'test_neg_user_artist.npy')))
        in_dim_dict = {ntype: -1 for ntype in g_test.ntypes}
    elif dataset_name == 'pubmed':
        load_path = Path(prefix, dataset_name)
        g_list, _ = dgl.load_graphs(str(load_path / 'graph.bin'))
        g_train, g_val, g_test = g_list
        train_val_test_idx = np.load(str(load_path / 'train_val_test_idx.npz'))
        train_eid_dict = {'DISEASE-and-DISEASE': th.tensor(train_val_test_idx['train_idx'])}
        val_eid_dict = {'DISEASE-and-DISEASE': th.tensor(train_val_test_idx['val_idx'])}
        test_eid_dict = {'DISEASE-and-DISEASE': th.tensor(train_val_test_idx['test_idx'])}
        val_neg_uv = th.tensor(np.load(str(load_path / 'val_neg_edges.npy')))
        test_neg_uv = th.tensor(np.load(str(load_path / 'test_neg_edges.npy')))
        in_dim_dict = {ntype: g_test.nodes[ntype].data['x'].shape[1] for ntype in g_test.ntypes}
    else:
        raise NotImplementedError

    g_train = g_train.long()
    g_val = g_val.long()
    g_test = g_test.long()
    train_eid_dict = {k: v.long() for k, v in train_eid_dict.items()}
    val_eid_dict = {k: v.long() for k, v in val_eid_dict.items()}
    test_eid_dict = {k: v.long() for k, v in test_eid_dict.items()}
    val_neg_uv = val_neg_uv.long()
    test_neg_uv = test_neg_uv.long()

    return (g_train, g_val, g_test), in_dim_dict, (train_eid_dict, val_eid_dict, test_eid_dict), (
        val_neg_uv, test_neg_uv)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def get_save_path(args, prefix="./saves", effective_config=None):
    dir_path = Path(prefix, args.model, args.dataset)
    dir_path.mkdir(parents=True, exist_ok=True)
    old_saves = [int(str(x.name)) for x in dir_path.iterdir() if x.is_dir() and str(x.name).isdigit()]
    if len(old_saves) == 0:
        save_num = 1
    else:
        save_num = max(old_saves) + 1
    dir_path = dir_path / str(save_num)
    dir_path.mkdir()

    # copy config files to the save dir
    shutil.copy("./configs/base.json", dir_path)
    shutil.copy(args.config, dir_path)

    # Archive the effective values of CLI switches and seed: neither config copy contains CLI parameters, and none of the 40 historical runs actually has a no_* field.
    payload = effective_config if effective_config is not None else vars(args)
    with dir_path.joinpath("run_args.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(payload), f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")

    return dir_path
