"""Chat-model factory. Two providers:

  groq : ChatGroq (v1-v3 generator, and the DeepEval judge in judge.py, which always uses Groq)
  xai  : Grok through xAI's OpenAI-compatible API (v4 generator and all v4 helper calls)

Helper calls (query split, rerank, compress) go through `aux_call`, which returns the text AND the token usage,
so their cost is counted in cost_per_query instead of being hidden.
"""
import json
import os
import re

from .config import GROQ_LLM_MODEL, GROQ_API_KEY, XAI_API_KEY, XAI_AUX_MODEL, XAI_BASE_URL, XAI_MODEL


def get_chat(provider: str = "groq", model: str = None, timeout: float = None, **kwargs):
    if provider == "xai":
        if not XAI_API_KEY:
            raise SystemExit("XAI_API_KEY is missing. Add it to backend/.env (create one at console.x.ai / grok.com/dashboard).")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or XAI_MODEL, base_url=XAI_BASE_URL, api_key=XAI_API_KEY, temperature=0,
                          stream_usage=True, timeout=timeout or float(os.getenv("XAI_TIMEOUT", "90")), max_retries=0, **kwargs)
    if provider == "groq":
        if not GROQ_API_KEY:
            raise SystemExit("GROQ_API_KEY is missing. Add it to backend/.env.")
        from langchain_groq import ChatGroq
        return ChatGroq(model=model or GROQ_LLM_MODEL, temperature=0, **kwargs)
    raise ValueError(f"unknown provider {provider!r}")


_aux = None


def aux_model():
    global _aux
    if _aux is None:
        _aux = get_chat("xai", XAI_AUX_MODEL, timeout=float(os.getenv("XAI_AUX_TIMEOUT", "45")))
    return _aux


def aux_call(prompt: str, usage: dict = None) -> str:
    """One helper call on the xAI aux model. Adds token usage to `usage` (keys aux_input_tokens / aux_output_tokens)."""
    msg = aux_model().invoke(prompt)
    if usage is not None:
        um = getattr(msg, "usage_metadata", None) or {}
        usage["aux_input_tokens"] = usage.get("aux_input_tokens", 0) + (um.get("input_tokens") or len(prompt) // 4)
        usage["aux_output_tokens"] = usage.get("aux_output_tokens", 0) + (um.get("output_tokens") or 0)
        usage["aux_calls"] = usage.get("aux_calls", 0) + 1
    content = msg.content
    if isinstance(content, list):                       # some providers return content blocks
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content or ""


def parse_json(raw: str):
    """First JSON object in the text, or None."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def aux_try(prompt: str, usage: dict):
    """aux_call that never stops the run: returns the reply text, or None if the helper call failed or timed out.
    Callers then fall back to a plain step (original question / original order / uncompressed chunks).
    Failures are counted in usage["aux_failed"] and show up in retrieval_detail of results.
    """
    try:
        return aux_call(prompt, usage)
    except SystemExit:
        raise
    except Exception as e:
        usage["aux_failed"] = usage.get("aux_failed", 0) + 1
        print(f"  [helper call failed, using fallback] {type(e).__name__}: {str(e)[:120]}")
        return None