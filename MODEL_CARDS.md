# External model records

No model weights are stored in this repository. The tables below list the revisions and checksums used in the experiments. Download each model from its official repository at the recorded revision and put the files where the experiment expects them.

## Frozen scoring and representation models

| Model | Revision | Local record |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | `src/trustreview/scoring_baselines/cosine_nli/results/provenance_cosine.json`, `src/trustreview/scoring_baselines/cosine_nli/results/model_files_manifest.json`, `third_party/baseline_sources/sources_manifest.json` |
| `cross-encoder/nli-deberta-v3-base` | `6c749ce3425cd33b46d187e45b92bbf96ee12ec7` | `src/trustreview/scoring_baselines/cosine_nli/results/provenance_nli.json`, `src/trustreview/scoring_baselines/cosine_nli/results/model_files_manifest.json` |
| AlignScore-large, backbone `roberta-large` | repository `yzha/AlignScore`, source commit `a0936d5afee642a46b22f6c02a163478447aa493`, checkpoint revision `8509e78d25bb914939fc585c626500c9b2944249` | `src/trustreview/scoring_baselines/alignscore_dovescore/results/provenance_alignscore_test.json` |

The provenance files record the per-file SHA256 values. For example, the MiniLM `model.safetensors` checksum is `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`, and the NLI `model.safetensors` checksum is `d8148c6d49e0a7925134294c56326c71fe0ab1dc390e37355e00c7efbb488afa`. The AlignScore checkpoint is 4,895,673,790 bytes with SHA256 `ff4336312b377edcbcdad5694a2d09d73dc4225422c0422d810aa7e78485e32d`.

The MiniLM snapshot used by the SBERT and Cosine-full experiments has 30 files at the fixed revision. `third_party/baseline_sources/sources_manifest.json` lists their checksums. The `all-MiniLM-L6-v2` model card declares Apache-2.0, and the `cross-encoder/nli-deberta-v3-base` provenance records Apache-2.0.

## DoveScore API model

We evaluated DoveScore through the official DeepSeek API with the request model `deepseek-flash`. At the recorded run time, the provider documented the serving version as DeepSeek-V4.1-Flash-1214. No API weights are distributed. The frozen scores used in the manuscript are in `src/trustreview/scoring_baselines/alignscore_dovescore/scores/dovescore/`. Calls made at another time or from another account produce a new scoring run and should be reported with their request date and returned model identifier.

## Main model

TrustReview M4 is trained from random initialization on the public constructed dataset. Code, configurations, per-seed runs and evaluation records are in `src/trustreview/core/`, `src/trustreview/training/main_reference/` and `src/trustreview/analysis/component_ablation/`. M4 needs no pretrained checkpoint.
