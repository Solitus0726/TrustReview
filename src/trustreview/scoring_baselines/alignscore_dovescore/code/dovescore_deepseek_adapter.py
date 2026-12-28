import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve()
DOVE_ROOT = HERE.parents[1] / "third_party" / "DoveScore"
if str(DOVE_ROOT) not in sys.path:
    sys.path.insert(0, str(DOVE_ROOT))

from openai import OpenAI
from DoveScore import DoveScoreEvaluator
from DoveScore.default_decomposer import DefaultDecomposer
from DoveScore.default_factchecker import DefaultFactChecker
from DoveScore.default_sorter import DefaultSorter

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def usage_to_dict(usage):
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return dict(usage)


class CallLedger:
    def __init__(self):
        self.calls = []

    def summary(self):
        success = [x for x in self.calls if x.get("ok")]
        failure = [x for x in self.calls if not x.get("ok")]
        usage = [x.get("usage", {}) for x in success]
        def total(key):
            return sum(int(u.get(key) or 0) for u in usage)
        return {
            "requests_total": len(self.calls),
            "requests_success": len(success),
            "requests_failed": len(failure),
            "prompt_tokens": total("prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "total_tokens": total("total_tokens"),
            "prompt_cache_hit_tokens": total("prompt_cache_hit_tokens"),
            "prompt_cache_miss_tokens": total("prompt_cache_miss_tokens"),
            "returned_models": sorted(set(str(x.get("returned_model")) for x in success)),
            "finish_reasons": sorted(set(str(x.get("finish_reason")) for x in success)),
            "reasoning_content_present_any": any(bool(x.get("reasoning_content_present")) for x in success),
            "wall_seconds": round(sum(float(x.get("duration_seconds") or 0.0) for x in self.calls), 3),
            "failure_types": sorted(set(str(x.get("error_type")) for x in failure)),
        }


class _ProxyCompletions:
    def __init__(self, real, ledger, component):
        self.real = real
        self.ledger = ledger
        self.component = component

    def parse(self, *args, **kwargs):
        extra = dict(kwargs.get("extra_body") or {})
        extra["thinking"] = {"type": "disabled"}
        kwargs["extra_body"] = extra
        rec = {
            "component": self.component,
            "started_at": utc_now(),
            "request_model": kwargs.get("model"),
            "temperature": kwargs.get("temperature"),
            "thinking": "disabled",
        }
        t0 = time.perf_counter()
        try:
            resp = self.real.parse(*args, **kwargs)
            rec["ok"] = True
            rec["returned_model"] = getattr(resp, "model", None)
            rec["request_id"] = getattr(resp, "id", None)
            rec["finish_reason"] = resp.choices[0].finish_reason
            rec["usage"] = usage_to_dict(getattr(resp, "usage", None))
            msg = resp.choices[0].message
            rec["reasoning_content_present"] = bool(getattr(msg, "reasoning_content", None))
            if self.component == "sorter":
                parsed = getattr(msg, "parsed", None)
                rec["parsed_events"] = getattr(parsed, "Events", None) if parsed is not None else None
            return resp
        except Exception as e:
            rec["ok"] = False
            rec["error_type"] = type(e).__name__
            rec["error"] = str(e)[:800]
            raise
        finally:
            rec["duration_seconds"] = round(time.perf_counter() - t0, 3)
            self.ledger.calls.append(rec)


class _ProxyChat:
    def __init__(self, real, ledger, component):
        self.completions = _ProxyCompletions(real.completions, ledger, component)


class _ProxyBeta:
    def __init__(self, real, ledger, component):
        self.chat = _ProxyChat(real.chat, ledger, component)


class _ProxyClient:
    def __init__(self, real, ledger, component):
        self.beta = _ProxyBeta(real.beta, ledger, component)


def build_evaluator(api_key, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL, timeout=180.0, max_retries=2):
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries)
    ledger = CallLedger()
    args = SimpleNamespace(
        backbone=model,
        api_key="not-used-through-default-modules",
        decomposer=DefaultDecomposer(model, _ProxyClient(client, ledger, "decomposer")),
        factchecker=DefaultFactChecker(model, _ProxyClient(client, ledger, "factchecker")),
        sorter=DefaultSorter(model, _ProxyClient(client, ledger, "sorter")),
    )
    return DoveScoreEvaluator(args), ledger
