# Read-only: print the tokenization-type breakdown for T4.7
import json
import os

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "t47_fulltext.json")
d = json.load(open(p, encoding="utf-8"))
L, R = d["llm_fabricated_modules"], d["real_reviews_body_only_terms"]
print('Main-text section coverage: %d / %d papers (this item is computable only on papers with main text)' % (d["n_section_papers"], d["n_total_papers"]))
print()
print('[1] Module names fabricated by LLM fake reviews')
print('    %d reviews; median %s technical words/review; total %d' % (L["n_reviews"], L["terms_per_review_median"], L["n_terms_total"]))
print('    total hit rate: abstract %.4f / body %.4f' % (L["hit_rate_in_title_abstract"], L["hit_rate_in_fulltext"]))
for k, v in L["by_term_type"].items():
    print('    [%-11s] n=%-5d abstract %.4f body %.4f'
          % (k, v["n"], v["hit_rate_in_title_abstract"] or -1, v["hit_rate_in_fulltext"] or -1))
print('    model-name-like tokens not found in the body either (first 12):')
print("      %s" % [e["term"] for e in L["sample_missing_model_like_terms"]][:12])
print()
print('[2] Technical terms mentioned by real reviews that are "present in the body but absent from the abstract"')
print('    %d reviews (%d sampled technical words)' % (R["n_reviews"], R["n_reviews_with_terms"]))
print('    proportion containing at least one: %.4f; such words account for %.4f of technical words on average' % (R["share_of_reviews"], R["mean_share_of_terms_body_only"]))
print('    high-frequency words: %s' % [t for t, _ in R["top_terms"]][:12])
