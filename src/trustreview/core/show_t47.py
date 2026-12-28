# 只读：打印 T4.7 的分词型明细
import json
import os

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "t47_fulltext.json")
d = json.load(open(p, encoding="utf-8"))
L, R = d["llm_fabricated_modules"], d["real_reviews_body_only_terms"]
print("正文章节覆盖: %d / %d 篇（本项只在有正文的论文上可算）" % (d["n_section_papers"], d["n_total_papers"]))
print()
print("[1] LLM 假评审编造的模块名")
print("    评审 %d 条；技术词中位 %s 个/条；合计 %d 个" % (L["n_reviews"], L["terms_per_review_median"], L["n_terms_total"]))
print("    合计命中率: 摘要 %.4f / 正文 %.4f" % (L["hit_rate_in_title_abstract"], L["hit_rate_in_fulltext"]))
for k, v in L["by_term_type"].items():
    print("    [%-11s] n=%-5d 摘要 %.4f 正文 %.4f"
          % (k, v["n"], v["hit_rate_in_title_abstract"] or -1, v["hit_rate_in_fulltext"] or -1))
print("    正文里也找不到的模型名式 token（前 12 个）:")
print("      %s" % [e["term"] for e in L["sample_missing_model_like_terms"]][:12])
print()
print("[2] 真评审提到「正文有而摘要无」的技术名词")
print("    评审 %d 条（%d 条抽到技术词）" % (R["n_reviews"], R["n_reviews_with_terms"]))
print("    至少含一个的占 %.4f；这类词平均占技术词 %.4f" % (R["share_of_reviews"], R["mean_share_of_terms_body_only"]))
print("    高频词: %s" % [t for t, _ in R["top_terms"]][:12])
