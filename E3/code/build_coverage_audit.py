#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

E3_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3_ROOT.parent))
import baseline_common as bc


def main():
    rows = []
    for split in ("validation", "test"):
        ca = bc.read_json(E3_ROOT / "results" / f"cosine_audit_{split}.json")
        na = bc.read_json(E3_ROOT / "results" / f"nli_audit_{split}.json")
        with open(E3_ROOT / "results" / f"nli_input_audit_{split}.csv", "r", encoding="utf-8", newline="") as f:
            nrows = list(csv.DictReader(f))
        with open(E3_ROOT / "scores" / f"cosine_full_{split}.csv", "r", encoding="utf-8", newline="") as f:
            cfull = list(csv.DictReader(f))
        rows += [
            {"method": "Cosine-single-window", "split": split, "n": ca["n"], "input_unit": "review or paper tokens >256; official single window", "exceeds_limit_count": ca["single_any_side_truncated_rows"], "exceeds_limit_total": ca["n"], "exceeds_fraction": ca["single_any_side_truncated_rows"] / ca["n"], "mean_windows": 1.0, "max_windows": 1, "min_token_coverage": None, "fallback_sentences": 0, "fallback_pairs": 0, "coverage_status": "official_single_window_truncates_by_design"},
            {"method": "Cosine-full", "split": split, "n": ca["n"], "input_unit": "content tokens covered by overlapping windows", "exceeds_limit_count": 0, "exceeds_limit_total": ca["n"], "exceeds_fraction": 0.0, "mean_windows": sum(int(r["n_review_windows"]) for r in cfull) / ca["n"], "max_windows": ca["max_review_windows"], "min_token_coverage": ca["full_coverage"], "fallback_sentences": 0, "fallback_pairs": 0, "coverage_status": "measured_token_window_union_coverage"},
            {"method": "NLI-single-window", "split": split, "n": na["n"], "input_unit": "whole-pair tokens >512; official longest_first", "exceeds_limit_count": na["n_single_truncated_rows"], "exceeds_limit_total": na["n"], "exceeds_fraction": na["n_single_truncated_rows"] / na["n"], "mean_windows": 1.0, "max_windows": 1, "min_token_coverage": None, "fallback_sentences": 0, "fallback_pairs": 0, "coverage_status": "official_single_window_truncates_by_design"},
            {"method": "NLI-sentence-mean", "split": split, "n": na["n"], "input_unit": "review sentences and token-window fallback", "exceeds_limit_count": 0, "exceeds_limit_total": na["n_sentences"], "exceeds_fraction": 0.0, "mean_windows": sum(int(r["sentence_windows"]) for r in nrows) / na["n"], "max_windows": max(int(r["sentence_windows"]) for r in nrows), "min_token_coverage": min(na["min_sentence_token_coverage"], na["min_paper_token_coverage"]), "fallback_sentences": na["n_fallback_sentences"], "fallback_pairs": na["n_fallback_pairs"], "coverage_status": "measured_full_token_coverage_with_prespecified_fallback"},
        ]
        aa = bc.read_json(bc.E2_ROOT / "results" / "alignscore_input_audit_summary.json")["splits"][split]
        with open(bc.E2_ROOT / "results" / f"alignscore_input_audit_{split}.csv", "r", encoding="utf-8", newline="") as f:
            arows = list(csv.DictReader(f))
        rows.append({"method": "AlignScore-large", "split": split, "n": aa["n_rows"], "input_unit": "nli_sp sentence-pair tokens >512; official truncation", "exceeds_limit_count": aa["n_pairs_over_max_length"], "exceeds_limit_total": aa["total_pairs"], "exceeds_fraction": aa["fraction_pairs_over_max_length"], "mean_windows": aa["total_pairs"] / aa["n_rows"], "max_windows": max(int(r["n_claim_sentences"]) * int(r["n_context_chunks"]) for r in arows), "min_token_coverage": None, "fallback_sentences": 0, "fallback_pairs": 0, "coverage_status": "official_nli_sp_with_rare_truncated_pairs"})
    fields = ["method", "split", "n", "input_unit", "exceeds_limit_count", "exceeds_limit_total", "exceeds_fraction", "mean_windows", "max_windows", "min_token_coverage", "fallback_sentences", "fallback_pairs", "coverage_status"]
    bc.write_csv(E3_ROOT / "results" / "coverage_audit.csv", fields, rows)
    print("COVERAGE_AUDIT_OK", len(rows))


if __name__ == "__main__":
    main()
