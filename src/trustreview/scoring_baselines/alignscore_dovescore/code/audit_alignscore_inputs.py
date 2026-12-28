#!/usr/bin/env python3
# Read-only tokenization audit of the official AlignScore nli_sp input construction.
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

E2_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(E2_ROOT.parents[2] / "hf_cache"))
sys.path.insert(0, str(E2_ROOT.parent))
import baseline_common as bc


def main():
    from nltk.tokenize import sent_tokenize
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roberta-large", local_files_only=True)
    max_len = int(tok.model_max_length)
    summary = {"tokenizer_model_max_length": max_len, "rule": "official AlignScore nli_sp chunk/sentence construction, truncation='only_first' at tokenizer max length", "splits": {}}
    for split in ("validation", "test"):
        inputs = bc.load_inputs(split)
        per = []
        total_pairs = over = total_sent = total_chunks = max_pair = 0
        rows_over = 0
        for r in inputs:
            premise_sents = sent_tokenize(r["paper_text"]) or [""]
            n_chunk = len(r["paper_text"].strip().split()) // 350 + 1
            n_chunk = max(len(premise_sents) // n_chunk, 1)
            chunks = [" ".join(premise_sents[i:i + n_chunk]) for i in range(0, len(premise_sents), n_chunk)]
            hypo_sents = sent_tokenize(r["review_text"])
            ns = len(hypo_sents); nc = len(chunks); npairs = ns * nc
            lens = []
            for c in chunks:
                for h in hypo_sents:
                    lens.append(len(tok(c, h, add_special_tokens=True, truncation=False)["input_ids"]))
            nover = sum(n > max_len for n in lens)
            total_pairs += npairs; over += nover; total_sent += ns; total_chunks += nc; max_pair = max(max_pair, max(lens)); rows_over += int(nover > 0)
            per.append({"row_id": r["row_id"], "n_claim_sentences": ns, "n_context_chunks": nc, "n_pairs": npairs, "n_pairs_over_max_length": nover, "max_pair_tokens": max(lens), "any_truncated_pair": int(nover > 0)})
        bc.write_csv(E2_ROOT / "results" / f"alignscore_input_audit_{split}.csv", ["row_id", "n_claim_sentences", "n_context_chunks", "n_pairs", "n_pairs_over_max_length", "max_pair_tokens", "any_truncated_pair"], per)
        summary["splits"][split] = {"n_rows": len(inputs), "total_claim_sentences": total_sent, "total_context_chunks": total_chunks, "total_pairs": total_pairs, "n_pairs_over_max_length": over, "fraction_pairs_over_max_length": over / total_pairs, "rows_with_any_over_max_length": rows_over, "max_pair_tokens": max_pair}
        print(split, summary["splits"][split], flush=True)
    bc.write_json(E2_ROOT / "results" / "alignscore_input_audit_summary.json", summary)
    print("AUDIT_OK", flush=True)


if __name__ == "__main__":
    main()
