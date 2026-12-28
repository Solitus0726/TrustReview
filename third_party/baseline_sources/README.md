# Adapted baseline sources

This directory holds the adapted baseline implementations used in the manuscript and the upstream files they import. Runners under `src/trustreview/baselines/trainable/code/` load these directories through `--official-root`.

| Method | Directory | Upstream commit | Adaptation |
|---|---|---|---|
| BPHGNN | `BPHGNN/` | `98e2b4afc35a78aefda16ae898d588477bea8edb` | Official `src.Model` layers and objective with a single-relation adapter. The runner patches the graph convolution to use dense adjacency for the recorded torch 1.10 environment and uses row-aligned dot-product InfoNCE. |
| MECCH | `MECCH/` | `1b817462ec49615178eacaa90d7ee3bea9014bfd` | Official MECCH model and objective with the constructed-data and evaluator adapter. A dictionary merge in the official forward is rewritten for Python 3.8. |
| DCMGNN | `DCMGNN/` | `98882ebe7a06e46c7e3d1c3e961044cd66b586c8` | Official DCMGNN model adapted to one relation, a text projection and a binary head. BPR and relation contrastive losses are removed. |
| sentence-transformers | `sentence-transformers/` | tag `v6.3.0`, commit `cddcaee3405a5efde83c1d98f89c6ebd6733dab6` | Library used by the frozen SBERT encoder baseline. Only package files needed at runtime and license/notice files are included. |

The repository includes only the upstream files that the runners import. Examples, test data and unrelated assets are omitted. `sources_manifest.json` records the full upstream provenance, including commit, Git tree SHA1, source ZIP SHA256 and the original file count. It also lists the SHA256 of every included source file.

## Running an adapted baseline

Run these commands from `/workspace/trustreview`. Each runner documents its options:

```bash
python src/trustreview/baselines/trainable/code/run_bphgnn.py --help
python src/trustreview/baselines/trainable/code/run_mecch.py --help
python src/trustreview/baselines/trainable/code/run_dcmgnn.py --help
python src/trustreview/baselines/trainable/code/run_sbert.py --help
```

Pass the matching directory here as `--official-root`, for example `--official-root third_party/baseline_sources/BPHGNN`. Per-run configurations and result files under `src/trustreview/baselines/trainable/` record the input data and graph arguments. The graph baselines use the Python 3.8, torch 1.10 and DGL 0.7 environment described in `docs/REPRODUCIBILITY.md`. DCMGNN needs Python 3.9 or newer. The SBERT encoder comes from the model snapshot listed in `MODEL_CARDS.md`, not from this directory.

## License and attribution

Upstream copyright notices and attribution remain in the source directories. `sentence-transformers` is Apache-2.0 and its LICENSE and NOTICE are copied under `licenses/`. The BPHGNN `notice.txt` exists but is empty. No licence file was found for MECCH or DCMGNN at the recorded revisions. These upstream files are not original project code and are not relicensed by this project. See `THIRD_PARTY_NOTICES.md` for the full statement.
