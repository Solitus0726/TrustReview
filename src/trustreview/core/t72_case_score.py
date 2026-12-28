# T7.2 案例判读结算：把人工判读结果与盲态对照表合起来算命中率与一致率。
#
# 两个数必须分开报，不能混：
#   * 命中率 = 人工判「对」的条数 / 总条数（问题只有「指出的位置对不对」）
#   * 一致率 = 人工判定与**模型检测判定**相同的条数 / 总条数
#     —— 模型判定是「这条被检出/漏检」，与「位置指得对不对」是两件事。
#     典型反例：模型漏检但位置指对了（本批案例 2），这时两个数会分叉。
# n=5 很小，故同时给 Wilson 95% 区间，避免把 5/5 写成「100% 准确」。
#
# 用法：在仓库根目录执行  D:\Python\python.exe "Full Experiments\code\t72_case_score.py"

import csv
import json
import os

R = os.path.join("Full Experiments", "results")
KEY = os.path.join(".tools", "t72_case_key.tsv")          # 盲态对照表（不入库）
VERD = os.path.join(R, "t72_case_verdicts.tsv")
OUT = os.path.join(R, "t72_case_score.json")
Z = 1.959963985


def wilson(k, n, z=Z):
    # Wilson score 区间：小样本比例不能只报点估计
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    key = list(csv.DictReader(open(KEY, encoding="utf-8"), delimiter="\t"))
    ver = list(csv.DictReader(open(VERD, encoding="utf-8"), delimiter="\t"))
    assert len(key) == len(ver), "判读条数与案例数不符"

    rows = []
    for k, v in zip(key, ver):
        assert k["case"] == v["case"], "案例编号对不上"
        model_hit = k["verdict_model"] != "模型漏检"
        human_ok = v["human_verdict"] == "对"
        rows.append({
            "case": int(k["case"]), "row_id": int(k["row_id"]),
            "source": k["source"], "prob_fake": float(k["prob_fake"]),
            "verdict_model": k["verdict_model"], "model_detected": model_hit,
            "human_verdict": v["human_verdict"], "human_note": v["human_note"],
            "agree_with_model_on_detection": (model_hit == (v["human_verdict"] == "对")),
        })

    n = len(rows)
    n_ok = sum(1 for r in rows if r["human_verdict"] == "对")
    n_agree = sum(1 for r in rows if r["agree_with_model_on_detection"])
    res = {
        "n_cases": n,
        "n_human_correct": n_ok,
        "hit_rate": n_ok / n,
        "hit_rate_wilson95": wilson(n_ok, n),
        "n_agree_with_model": n_agree,
        "agreement_with_model_detection": n_agree / n,
        "agreement_wilson95": wilson(n_agree, n),
        "judge": "用户本人（单一判读者，非盲于项目背景）",
        "question": "指出的位置对不对（对 / 不对 / 说不清）",
        "note": "命中率只针对「位置」；一致率是人工判定与**模型检测判定**（检出/漏检）的相同比例。"
                "两者不可互换：案例 2 模型漏检但位置判对，两数因此分叉。"
                "n=5 极小，必须连同 Wilson 区间报，不得写成「100% 准确」。",
        "rows": rows,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("命中率 %d/%d = %.4f，Wilson 95%% [%.4f, %.4f]"
          % (n_ok, n, res["hit_rate"], *res["hit_rate_wilson95"]))
    print("与模型检测判定一致率 %d/%d = %.4f，Wilson 95%% [%.4f, %.4f]"
          % (n_agree, n, res["agreement_with_model_detection"],
             *res["agreement_wilson95"]))
    print("写出", OUT)


if __name__ == "__main__":
    main()
