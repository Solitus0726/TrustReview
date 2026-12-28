#!/usr/bin/env python
"""Write the final E4 provenance manifest from archived local files."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

E4 = Path(__file__).resolve().parents[1]
ROOT = E4.parents[2]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    audits = {
        "result": json.loads((E4 / "results/E4_final_audit.json").read_text(encoding="utf-8")),
        "graph_m4_3t": json.loads((E4 / "results/graph_audit_m4_3t.json").read_text(encoding="utf-8")),
        "graph_m4_2t_writes": json.loads((E4 / "results/graph_audit_m4_2t_writes.json").read_text(encoding="utf-8")),
        "reuse": json.loads((E4 / "results/E4_reuse_audit.json").read_text(encoding="utf-8")),
    }
    assert audits["result"]["passed"]
    assert audits["graph_m4_3t"]["all_passed"] and audits["graph_m4_2t_writes"]["all_passed"]
    assert audits["reuse"]["all_passed"]
    files = {}
    for group in ("e4_m4_3t", "e4_m4_2t_writes"):
        for seed in range(5):
            d = E4 / "runs/prod" / group / ("seed_{}".format(seed))
            files[d.relative_to(E4).as_posix()] = {
                p.name: sha(p) for p in sorted(d.iterdir()) if p.is_file()
            }
    outputs = {}
    for p in sorted((E4 / "results").glob("*")):
        if p.is_file() and p.name != "E4_provenance.json":
            outputs[p.name] = sha(p)
    logs = {p.name: sha(p) for p in sorted((E4 / "logs/train").glob("*.log"))}
    local_graphs = {
        "data/e4_m4_3t/graph.bin": sha(E4 / "data/e4_m4_3t/graph.bin"),
        "data/e4_m4_2t_writes/graph.bin": sha(E4 / "data/e4_m4_2t_writes/graph.bin"),
    }
    code = {p.relative_to(E4).as_posix(): sha(p) for p in sorted((E4 / "code").iterdir()) if p.is_file()}
    configs = {p.name: sha(p) for p in sorted((E4 / "configs").iterdir()) if p.is_file()}
    legacy = ROOT / "Full Experiments/code"
    source_files = {}
    for rel in ("main.py", "utils.py", "configs/base.json", "configs/MECCH.json",
                "experiment/node_classification.py", "experiment/utils.py",
                "model/MECCH.py", "model/modules.py", "model/utils.py"):
        source_files[rel] = sha(legacy / rel)
    input_hashes = {
        "csv": "aaab888ce805da3aa0f590dc46c6579fbc9727c4d89871bedc17eb7cb971f46f",
        "e1_split": "bb624008e1b6a8d1bf6d5770f2ac0010667d02f7263c2d874ce3e82338f826a9",
        "feat_all_npz": "00b688c22e82dbf703f627e4fe94d91bd94201d97a43ac195345d0837efc0b3a",
        "base_2t_graph": "3caf56f0c4e8bb5420974bd5f115fa9faa74237b1a66e4f9f0f009a115542bbc",
    }
    prov = {
        "status": "complete",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "plan": '../E4experiment_plan.md',
        "protocol": "predeclared 4 contrasts x 3 metrics = 12 tests, Holm m=12, alpha=.05, equivalence +/-.01, 1000 paper-cluster bootstrap draws",
        "fixed_input_sha256": input_hashes,
        "new_graph_sha256": {
            "M4|3t": "a505eaf28b055f43f3e7ff243b649396fbd5ffd652524c39da333188e22b0a25",
            "M4|2t+writes": "dc4e7d1d31282811f87b1e0830bd8ba9a3f567765bbfb47b9c70aa8286a46621",
        },
        "new_graph_meta": {
            "M4|3t": "results/graph_meta/m4_3t_meta.json",
            "M4|2t+writes": "results/graph_meta/m4_2t_writes_meta.json",
        },
        "environment": {
            "python": "3.8.20", "torch": "1.10.2+cu113", "dgl": "0.7.2 (dgl-cuda11.3 conda)",
            "numpy": "1.21.6", "scipy": "1.10.1", "pandas": "1.5.3", "scikit_learn": "1.3.2",
            "cudatoolkit": "11.3.1", "gpu": "NVIDIA A100-SXM4-40GB 40960MiB", "driver": "550.127.05",
            "note": "DGL package's tensoradapter_pytorch_1.10.0.so symlinked to expected 1.10.2 filename; CUDA/LD_LIBRARY_PATH and actual package freeze in results/E4_environment.txt",
        },
        "new_run_files_sha256": files,
        "result_files_sha256": outputs,
        "training_log_sha256": logs,
        "training_logs_archive_sha256": sha(E4 / "logs/E4_training_logs.tar.gz"),
        "downloaded_graph_sha256": local_graphs,
        "e4_code_sha256": code,
        "effective_config_sha256": configs,
        "reused_source_sha256": source_files,
        "audits": {"final": "passed", "graph_full_checks": audits["graph_m4_3t"]["n_checks"],
                   "graph_nested_checks": audits["graph_m4_2t_writes"]["n_checks"],
                   "reuse_checks": audits["reuse"]["n_checks"]},
        "formal_training_window_local": {"start": "2026-12-16T12:07:23+08:00", "end": "2026-12-16T13:43:45+08:00",
                                         "wall_seconds": 5782, "concurrency": "two jobs on one A100",
                                         "sum_of_per_run_wall_seconds": 10913.8},
        "notes": [
            "No relation-wise ablation or parameter-matched retraining was run because the predeclared total effect was equivalent, not superior.",
            "WallSeconds covers epoch loop through final test and includes two-way contention; it is not a single-job speed benchmark.",
            "No review-review similarity edges were constructed.",
            "Reviewer initial features are the complete 5005-dim M4 review vector of their sole authored review, checked exactly equal.",
        ],
    }
    (E4 / "results/E4_provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote E4_provenance.json")


if __name__ == "__main__":
    main()
