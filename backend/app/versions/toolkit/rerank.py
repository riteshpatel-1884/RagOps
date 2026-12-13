"""Rerankers. FlashRank = tiny CPU cross-encoder (a small file is downloaded once). LLM = xAI picks the passages.

Both return [(index, score)] best first. The caller keeps the entries whose score is within `rerank_cutoff`
of the best one (never fewer than min_k, never more than top_k).
  flashrank : real relevance scores
  llm       : 1.0 for every passage the model says is needed to answer, 0.0 for the rest (so the cutoff drops the rest)
"""
from .config import CACHE_DIR, FLASHRANK_MODEL, RERANKER
from .llm import aux_try, parse_json


class FlashRankReranker:
    name = "flashrank"

    def __init__(self, model_name=None):
        from flashrank import Ranker
        self.ranker = Ranker(model_name=model_name or FLASHRANK_MODEL, cache_dir=str(CACHE_DIR / "flashrank"))

    def rerank(self, query, texts, usage=None):
        from flashrank import RerankRequest
        res = self.ranker.rerank(RerankRequest(query=query, passages=[{"id": i, "text": t} for i, t in enumerate(texts)]))
        return [(int(r["id"]), float(r["score"])) for r in res]          # already sorted best first


class LLMReranker:
    name = "llm"

    def rerank(self, query, texts, usage=None):
        listing = "\n\n".join(f"[{i}] {t[:1200]}" for i, t in enumerate(texts))
        prompt = (f"Question: {query}\n\nPassages:\n{listing}\n\n"
                  "Choose the passages that contain information needed to answer the question (every part of it). "
                  "Leave out passages that only share keywords or are about a different topic. "
                  'Reply with JSON only: {"needed": [passage ids, most useful first]}')
        data = parse_json(aux_try(prompt, usage)) or {}
        order = []
        for i in data.get("needed", []):
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(texts) and i not in order:
                order.append(i)
        rest = [i for i in range(len(texts)) if i not in order]
        return [(i, 1.0) for i in order] + [(i, 0.0) for i in rest]


_cache = {}


def get_reranker(name=None, model=None):
    name = name or RERANKER
    key = (name, model)
    if key not in _cache:
        _cache[key] = LLMReranker() if name == "llm" else FlashRankReranker(model)
    return _cache[key]