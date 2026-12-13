"""Query splitting and sentence-level context compression (v4). Both use the xAI aux model.

Why: DeepEval's context relevancy is the share of statements in the retrieved context that are relevant to the
question. Gold evidence is ~100 characters, so sending whole 800-character chunks caps the score. After the
chunks are chosen, only the sentences / table rows that help answer the question are kept.

Safe by design: if the model's reply cannot be parsed, or it keeps nothing, the uncompressed chunks are used.
"""
import re

from .llm import aux_try, parse_json

_SENT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9•(\"'₹])")
_decomposed = {}


def decompose(question: str, max_sub: int, usage: dict) -> list:
    """['original question', 'sub question', ...]. Single-part questions come back unchanged (no extra search)."""
    if question in _decomposed:
        return _decomposed[question]
    prompt = (
        "You prepare search queries for an employee-handbook search engine.\n"
        f"Question: {question}\n\n"
        "If the question has ONE part and needs one fact, reply with an empty list.\n"
        "If it has several parts, or needs one fact to find another (e.g. 'who does X report to and what is that "
        f"person's designation'), split it into at most {max_sub} short, self-contained search queries, one per fact to look up.\n"
        'Reply with JSON only: {"queries": []}')
    data = parse_json(aux_try(prompt, usage)) or {}
    subs = [q.strip() for q in data.get("queries", []) if isinstance(q, str) and q.strip() and q.strip() != question]
    out = [question] + subs[:max_sub]
    if not usage.get("aux_failed"):                      # do not cache a fallback that came from a failed call
        _decomposed[question] = out
    return out


def split_units(text: str):
    """[(start, end)] character spans of sentences / lines / table rows inside one chunk."""
    spans = []
    pos = 0
    for line in text.split("\n"):
        line_start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        last = 0
        for m in _SENT.finditer(line):
            spans.append((line_start + last, line_start + m.start()))
            last = m.end()
        spans.append((line_start + last, line_start + len(line)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def compress(question_block: str, contexts: list, pad: int, usage: dict):
    """contexts = [{'text','page','source',...}]. Returns (new_contexts, info)."""
    units = []                                   # (context index, start, end)
    listing = []
    for ci, c in enumerate(contexts):
        for a, b in split_units(c["text"]):
            listing.append(f"[{len(units)}] (p.{c['page']}) {c['text'][a:b]}")
            units.append((ci, a, b))
    before = sum(len(c["text"]) for c in contexts)
    if not units:
        return contexts, {"compressed": False, "chars_before": before, "chars_after": before}

    prompt = (
        f"{question_block}\n\nNumbered sentences from the handbook:\n" + "\n".join(listing) + "\n\n"
        "Choose the sentences needed to answer the question completely: the exact facts (numbers, dates, names, "
        "conditions, list items, table rows) and any sentence that defines a term those facts depend on. "
        "Leave out everything else. Do not add sentences that merely share keywords. "
        'Reply with JSON only: {"keep": [sentence numbers]}')
    data = parse_json(aux_try(prompt, usage)) or {}
    keep = set()
    for i in data.get("keep", []):
        try:
            if 0 <= int(i) < len(units):
                keep.add(int(i))
        except (TypeError, ValueError):
            continue
    if not keep:                                 # unparsable or empty answer: never starve the generator
        return contexts, {"compressed": False, "chars_before": before, "chars_after": before}

    if pad:
        keep |= {j for i in list(keep) for j in range(i - pad, i + pad + 1) if 0 <= j < len(units) and units[j][0] == units[i][0]}

    out = []
    for ci, c in enumerate(contexts):
        idx = sorted(i for i in keep if units[i][0] == ci)
        if not idx:
            continue
        runs, run = [], [idx[0]]
        for i in idx[1:]:
            if i == run[-1] + 1:
                run.append(i)
            else:
                runs.append(run)
                run = [i]
        runs.append(run)
        # consecutive sentences stay one verbatim span of the original chunk (so evidence snippets still match)
        text = "\n".join(c["text"][units[r[0]][1]:units[r[-1]][2]] for r in runs)
        out.append({**c, "text": text})
    after = sum(len(c["text"]) for c in out)
    return out, {"compressed": True, "chars_before": before, "chars_after": after}