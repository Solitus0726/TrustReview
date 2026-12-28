# Data card: constructed fake peer review dataset

## Summary

This data card describes a binary review-authenticity benchmark. Each record combines paper metadata with peer-review text. The dataset contains 13,747 review records linked to 2,896 papers.

The public file is `data/constructed_reviews.csv` (52,519,290 bytes, SHA256 `aaab888ce805da3aa0f590dc46c6579fbc9727c4d89871bedc17eb7cb971f46f`).

## Fields

| Column | Description |
|---|---|
| `Paper_id` | Paper identifier |
| `title` | Paper title |
| `abstract` | Paper abstract |
| `reviewer` | Per-row anonymous reviewer identifier such as `reviewer_1` |
| `review` | Review text |
| `label` | 0 for real review, 1 for fake review |
| `source` | `original_review`, `LLM`, or `concatenate` |
| `file_source` | Original file reference where available. It is empty for the LLM-source rows. |

The public CSV differs from the internal working copy only in 14 ASCII normalizations: 13 full-width punctuation characters and one full-width Latin letter in review text. The reviewer field contains anonymous identifiers, not reviewer names. Abstract is empty for three records. `file_source` is empty for the 3,738 rows with `source=LLM`.

## Counts

| Source | Label 0 | Label 1 | Total |
|---|---:|---:|---:|
| `original_review` | 6,359 | 0 | 6,359 |
| `LLM` | 796 | 2,942 | 3,738 |
| `concatenate` | 0 | 3,650 | 3,650 |
| Total | 7,155 | 6,592 | 13,747 |

The fixed paper-level split is in `data/splits/e1_split.csv`. It has 13,747 rows and an additional `row_id` field. The split sizes are 9,629 training, 2,051 validation, and 2,067 test rows. Its SHA256 is `bb624008e1b6a8d1bf6d5770f2ac0010667d02f7263c2d874ce3e82338f826a9`.

## Provenance

The dataset was built for research use from scholarly paper and peer-review material, including PeerRead-derived content. The repository does not redistribute the original PeerRead materials. PeerRead's official repository, https://github.com/allenai/PeerRead, states that its data are subject to a Creative Commons Public License and that some sections require the original access instructions. The `source` field records the composition of each row. No third-party raw archive is included.

The main feature snapshot, `data/arm_weights/feat_all.npz` (1,483,089 bytes, SHA256 `00b688c22e82dbf703f627e4fe94d91bd94201d97a43ac195345d0837efc0b3a`), contains one row per review with the final consistency features and the metadata of the generator that produced them.

## Intended use and license

The benchmark is intended for research on fake peer review detection. The project's original code and constructed dataset are released under the Apache License 2.0. Third-party text, weights and source code keep their own terms, as described in `THIRD_PARTY_NOTICES.md`. Users should follow the original access conditions for review and manuscript text and should not use the data to identify reviewers or authors.
