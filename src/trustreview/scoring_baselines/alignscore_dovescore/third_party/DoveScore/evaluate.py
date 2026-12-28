import json
import argparse
import sys
from tqdm import tqdm
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

sys.path.append("baselines")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="bench/montageLies.json")
    parser.add_argument("--evaluator", type=str, required=True, 
                       choices=["rouge", "summac", "alignscore", "factscore", 
                               "llmzs_openai", "llmzs_qwen", "llmzs_llama", "dovescore"])
    parser.add_argument("--backbone", type=str, required=True,
                       choices=["rouge-1", "rouge-2", "rouge-l", "summac_conv", "summac_zs",
                               "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B",
                               "Qwen/Qwen3-14B", "Qwen/Qwen3-32B",
                               "meta-llama/Llama-3.3-70B-Instruct",
                               "meta-llama/Llama-3.2-1B-Instruct",
                               "meta-llama/Llama-3.2-3B-Instruct", 
                               "meta-llama/Llama-3.1-8B-Instruct",
                               "gpt-4o-mini-2024-07-18"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_path", type=str, default="results/scores.json")
    parser.add_argument("--api_key", type=str, default=None)
    return parser.parse_args()

def load_evaluator(args):
    if args.evaluator == "rouge":
        from baselines.evaluator_rouge import RougeEvaluator as evaluator
    elif args.evaluator == "summac":
        from baselines.evaluator_summac import SummacEvaluator as evaluator
    elif args.evaluator == "alignscore":
        from baselines.evaluator_alignscore import AlignScoreEvaluator as evaluator
    elif args.evaluator == "factscore":
        from baselines.evaluator_factscore import FactScoreEvaluator as evaluator
    elif args.evaluator == "llmzs_openai":
        from baselines.evaluator_llmzs_openai import OpenAIEvaluator as evaluator
    elif args.evaluator == "llmzs_qwen":
        from baselines.evaluator_llmzs_qwen import QwenEvaluator as evaluator
    elif args.evaluator == "llmzs_llama":
        from baselines.evaluator_llmzs_llama import LlamaEvaluator as evaluator
    elif args.evaluator == "dovescore":
        from DoveScore import DoveScoreEvaluator as evaluator
    else:
        raise ValueError(f"Evaluator {args.evaluator} not found")
    return evaluator(args)

def evaluate_pair(evaluator, source, target):
    source = " ".join(source.split())
    target = " ".join(target.split())
    return evaluator.evaluate(source, target)

def evaluate_montage_lies(data, evaluator):
    score_dict = {}
    
    for target_key in ["truth", "rephrased_truth"]:
        scores = []
        for item in tqdm(data, desc=target_key):
            score = evaluate_pair(evaluator, item["source_text"], item[target_key])
            scores.append(score)
        score_dict[target_key] = scores

    # Evaluate different difficulty levels
    difficulties = ["easy", "medium", "hard", "extreme"]
    for is_rephrased in [False, True]:
        prefix = "rephrased_" if is_rephrased else ""
        for difficulty in difficulties:
            target_key = prefix + difficulty + "_lies"
            scores = []
            for item in tqdm(data, desc=target_key):
                score = evaluate_pair(evaluator, item["source_text"], 
                                    item[target_key])
                scores.append(score)
            score_dict[target_key] = scores
            
    return score_dict

def compute_auc(data):
    gold_scores = data["truth"] + data["rephrased_truth"]
    gold_labels = [1] * len(gold_scores)

    easy_scores = data["easy_lies"] + data["rephrased_easy_lies"]
    easy_labels = [0] * len(easy_scores)
    auc_easy = roc_auc_score(gold_labels + easy_labels, gold_scores + easy_scores)

    medium_scores = data["medium_lies"] + data["rephrased_medium_lies"]
    medium_labels = [0] * len(medium_scores)
    auc_medium = roc_auc_score(gold_labels + medium_labels, gold_scores + medium_scores)

    hard_scores = data["hard_lies"] + data["rephrased_hard_lies"]
    hard_labels = [0] * len(hard_scores)
    auc_hard = roc_auc_score(gold_labels + hard_labels, gold_scores + hard_scores)

    extreme_scores = data["extreme_lies"] + data["rephrased_extreme_lies"]
    extreme_labels = [0] * len(extreme_scores)
    auc_extreme = roc_auc_score(gold_labels + extreme_labels, gold_scores + extreme_scores)

    return auc_easy, auc_medium, auc_hard, auc_extreme, (auc_easy+auc_medium+auc_hard+auc_extreme)/4*100

def main():
    args = parse_args()
    evaluator = load_evaluator(args)
    data = load_dataset("Dannalily/MontageLie")

    score_dict = evaluate_montage_lies(data, evaluator)
    
    with open(args.output_path, "w") as f:
        json.dump(score_dict, f)

    auc_easy, auc_medium, auc_hard, auc_extreme, avg_auc = compute_auc(score_dict)
    print(f"AUCROC Gold vs Easy: {auc_easy*100:.2f}%")
    print(f"AUCROC Gold vs Medium: {auc_medium*100:.2f}%")
    print(f"AUCROC Gold vs Hard: {auc_hard*100:.2f}%")
    print(f"AUCROC Gold vs Extreme: {auc_extreme*100:.2f}%")
    print(f"AVG: {avg_auc:.2f}%")

if __name__ == "__main__":
    main()
