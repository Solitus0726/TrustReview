from openai import OpenAI
from typing import Dict, Any
from .default_decomposer import DefaultDecomposer
from .default_factchecker import DefaultFactChecker
from .default_sorter import DefaultSorter
from math import comb
class DoveScoreEvaluator:
    def __init__(self, args):
        self.decomposer = getattr(args, 'decomposer', None) or DefaultDecomposer(args.backbone, OpenAI(api_key=args.api_key))
        self.factchecker = getattr(args, 'factchecker', None) or DefaultFactChecker(args.backbone, OpenAI(api_key=args.api_key))
        self.sorter = getattr(args, 'sorter', None) or DefaultSorter(args.backbone, OpenAI(api_key=args.api_key))

    @staticmethod
    def _count_inversions(arr, order_map):
        inv = 0
        for i in range(len(arr)):
            for j in range(i+1, len(arr)):
                if order_map[arr[i]] > order_map[arr[j]]:
                    inv += 1
        return inv

    @staticmethod
    def _max_inversions(n):
        return comb(n, 2)

    def _shuffle_degree(self, original, permuted):
        omap = {v:i for i,v in enumerate(original)}
        inv = self._count_inversions(permuted, omap)
        max_inv = self._max_inversions(len(original))
        return inv / max_inv if max_inv else 0

    def evaluate(self, source: str, target: str) -> Dict[str, Any]:
        events, descriptives = self.decomposer.decompose(target)
        assert events or descriptives, "No facts extracted"

        event_scores = [self.factchecker.check(source, e) for e in events] if events else []
        desc_scores = [self.factchecker.check(source, d) for d in descriptives] if descriptives else []
        event_score = sum(event_scores)/len(event_scores) if event_scores else 0
        desc_score = sum(desc_scores)/len(desc_scores) if desc_scores else 0

        ordered_src, ordered_tgt, order_score = [], [], 0
        if events and any(event_scores):
            valid = [e for e, ok in zip(events, event_scores) if ok]
            ordered_src = self.sorter.sort(source, valid)
            ordered_tgt = self.sorter.sort(target, valid)
            if ordered_src == ordered_tgt:
                order_score = 1
            else:
                order_score = 1 - self._shuffle_degree(ordered_src, ordered_tgt)

        w = len(events)/(len(events)+len(descriptives)) if events and descriptives else (1 if events else 0)
        total = w * event_score * order_score + (1-w) * desc_score

        return {
            "total_score": total,
            "event_score": event_score,
            "order_score": order_score,
            "descriptive_score": desc_score,
            "events": events,
            "descriptives": descriptives,
            "event_scores": event_scores,
            "descriptive_scores": desc_scores,
            "ordered_source": ordered_src,
            "ordered_target": ordered_tgt
        }