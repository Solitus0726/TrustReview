# Third-party notices

This repository includes original TrustReview code and a constructed dataset released under Apache License 2.0. The following third-party materials remain subject to their own terms. This notice records provenance and does not relicense those materials.

## Source code included for baseline reproduction

| Path | Upstream source | Revision | License record |
|---|---|---|---|
| `third_party/baseline_sources/BPHGNN/` | `FuChF/BPHGNN` | `98e2b4afc35a78aefda16ae898d588477bea8edb` | Upstream `notice.txt` is present and empty. No license text was found at this revision. |
| `third_party/baseline_sources/MECCH/` | `cynricfu/MECCH` | `1b817462ec49615178eacaa90d7ee3bea9014bfd` | No license text was found at this revision |
| `third_party/baseline_sources/DCMGNN/` | `lx970414/TKDE-DCMGNN` | `98882ebe7a06e46c7e3d1c3e961044cd66b586c8` | No license text was found at this revision |
| `third_party/baseline_sources/sentence-transformers/` | `huggingface/sentence-transformers` v6.3.0 | `cddcaee3405a5efde83c1d98f89c6ebd6733dab6` | Apache-2.0. LICENSE and NOTICE retained under `third_party/baseline_sources/licenses/`. |
| `src/trustreview/scoring_baselines/alignscore_dovescore/third_party/AlignScore/` | `yzha/AlignScore` | `a0936d5afee642a46b22f6c02a163478447aa493` | Upstream license file retained in the source directory |
| `src/trustreview/scoring_baselines/alignscore_dovescore/third_party/DoveScore/` | `dannalily/DoveScore` | `9ccdc7510fd1e57e12a88d2cec58fd6f47bbdae2` | Apache-2.0. Upstream files retained. |
| `src/trustreview/core/` | TrustReview M4 implementation derived from the MECCH code basis | See `src/trustreview/core/README.md` | See upstream MECCH README for attribution |

BPHGNN, MECCH, and DCMGNN are included as adapted versions for reproducible evaluation. Their upstream files retain their original copyright notices and authorship. No license was found in the upstream repositories at the recorded revisions. They are not claimed to be released by their authors under this project's Apache-2.0 license.

The GCN, GAT, FAME, and DMGI methods in `src/trustreview/baselines/trainable/code/` are task adaptations implemented in this project and are identified as such in the result documentation.

## Data and models

ReviewCritique is not redistributed. Its official repository is https://github.com/jiangshdd/ReviewCritique at commit `629932bcfa31879b1df1e011e3cd7188aa3b9b46`. Its custom Apache NON-AI 2.0 terms apply to the original data. The repository includes only the download script, source checksums, indexes, derived numeric statistics, and predictions.

PeerRead source archives are not redistributed. The constructed dataset records its source composition in the `source` column. Refer to the PeerRead repository for the original dataset terms.

Model weights are not stored in Git. The external pretrained models and checkpoints are identified in `MODEL_CARDS.md` and retain their upstream licenses.
