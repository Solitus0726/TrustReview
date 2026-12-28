# Reproducibility guide

## Environment

The repository uses two Python stacks from the original experiments:

- The graph stack used for the M4 experiments and the E10 graph baselines: Python 3.8.20, PyTorch 1.10.2, DGL 0.7.2, NumPy 1.21.6, scikit-learn 1.3.2, and SciPy 1.10.1. The local default paths assume installation under `/opt/conda/envs/e4`. Environment details are recorded in `E4/results/E4_environment.txt`.
- The scoring and SBERT stack: Python 3.12.7, PyTorch 2.7.1, transformers 4.51.3, NumPy 2.2.4, and scikit-learn 1.6.1. The model-specific provenance files record the exact libraries and devices used.

The code uses `/workspace/trustreview` as the repository root in recorded paths. Clone the repository there so those paths resolve:

```bash
git clone https://github.com/Solitus0726/TrustReview.git /workspace/trustreview
cd /workspace/trustreview
python3 scripts/verify_data.py
```

The verification helper uses only the standard library. It checks the dataset, fixed split, and final feature snapshot against their recorded SHA256 digests.

## Data and model inputs

The published data are `data/constructed_reviews.csv` and `data/splits/e1_split.csv`. The final feature snapshot is `data/arm_weights/feat_all.npz`. The code and outputs retain their source-generated paths at `/workspace/trustreview/...`.

Model weights are not stored here. Download each fixed model revision listed in `MODEL_CARDS.md` from its official source and verify its recorded SHA256 values. The per-experiment provenance files give the expected local paths, for example `E3/results/provenance_cosine.json` and `E2/results/provenance_alignscore_test.json`.

ReviewCritique is also not redistributed. Use `E7/code/download_e7_reviewcritique.py` to obtain the official snapshot and check `E7_source_snapshot.json` and the recorded hashes before reconstructing derived inputs with the supplied preparation scripts.

## API credential

DoveScore calls the DeepSeek official API. Supply your own credential through an environment variable:

```bash
export DEEPSEEK_API_KEY="your-key"
python E2/code/score_dovescore.py --split validation --pass-name primary
```

The public version of the scoring code reads `DEEPSEEK_API_KEY`. It does not contain a default key path. An optional `--key-file` points to a file outside the repository. Never commit a credential. The scoring service returned slightly different answers across repeated calls at temperature 0. The manuscript uses the archived frozen scores in `E2/scores/dovescore/`. New calls should be reported with their date and returned model identifier.

## Recomputing the RQ2 table

The fastest end-to-end numerical check is the RQ2 ablation. It uses the published predictions, without retraining:

```bash
python E13/code/recompute_rq2_reuse_e4.py
```

The script reads the original M4 Full five-seed predictions from `E13/reference/full_2t/`, the four current variants from `E13/runs/`, the original evaluation table `E4/results/E4_per_seed.csv`, and the shared bootstrap weights `E2/results/bootstrap_test_weights.npz`. It writes `E13/results/E13_confirmatory_12_reuseE4.csv` and `E13/results/E13_rq2_reuse_e4_recompute_audit.json`. For the current data it reproduces the manuscript table: all 60 seed-level metric differences are negative and all 12 mean differences are negative.

## Full experiments

The source, configurations and per-seed artifacts for all current experiments are in `E2/` through `E13/`, excluding the historical E1 and E9 directories. Each experiment directory follows its original manuscript naming. Use the following entry points to navigate:

- Main M4 model code: `m4/main.py` and `m4/README.md`.
- Graph construction: `m4/build_merged_graph.py` and the experiment-specific build scripts in `E4/code`, `E7/code`, `E8/code`, `E10/code`, `E11/code`.
- Feature construction: `m4/make_feature_arms.py`, `m4/claim_segmenter.py`, and `m4/edge_weight.py`.
- Graph experiments: `E4/code/`, `E10/code/`, `E11/code/`, `E13/code/`.
- Frozen scoring: `E2/code/score_alignscore.py`, `E2/code/score_dovescore.py`, `E3/code/score_cosine.py`, `E3/code/score_nli.py`.
- Text baselines: `E10/code/run_sbert.py`, `E12/code/run_e12.py`.
- Adapted external baselines: `baseline_sources/` and `E10/code/run_bphgnn.py`, `run_mecch.py`, `run_dcmgnn.py`, `run_sbert.py`.

Each script exposes its command-line options with `--help`. The per-run `run_args.json`, `config.json` or `result.json` files record the exact values used for the archived runs. Use those values rather than changing a knob and expecting the archived numbers. Output locations can be redirected to a writable directory when running.

## Reading archived results

`docs/RESULTS_INDEX.md` maps each reported experiment to its canonical files. Per-seed predictions are stored as `.npz` files with `node_id`, `logits`, `prob`, and `label`, so the reported metrics can be recomputed without rerunning a model. Aggregate CSVs and audit JSON files are included alongside them. Bootstrap arrays that are shared across analyses are stored once and referenced by path.

## What is deliberately not included

Model checkpoints, optimizer states, large graph and window caches, repeated archive bundles, and superseded experimental versions are not distributed in Git. Their deterministic construction is covered by the code and configuration records. The unconfirmed-license upstream baselines are included only as adapted versions with attribution, and their files remain subject to their original terms as stated in `THIRD_PARTY_NOTICES.md`.
