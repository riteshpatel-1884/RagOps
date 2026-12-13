"""Single place for every setting. Edit VERSIONS to change what a version does."""
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[3]          # .../backend
VERSIONS_DIR = Path(__file__).resolve().parents[1]         # .../backend/app/versions
load_dotenv(BACKEND_DIR / ".env")

PDF_DIR = BACKEND_DIR / "pdfs"                             # every *.pdf in here is indexed (drop new PDFs here)


def _pick_cache_dir() -> Path:
    """backend/.cache normally. On hosts with a read-only app folder (Vercel, Lambda) fall back to the temp dir."""
    want = Path(os.getenv("RAGOPS_CACHE_DIR") or (BACKEND_DIR / ".cache"))
    try:
        want.mkdir(parents=True, exist_ok=True)
        probe = want / ".write_test"
        probe.touch()
        probe.unlink()
        return want
    except OSError:
        import tempfile
        fallback = Path(tempfile.gettempdir()) / "ragops_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


CACHE_DIR = _pick_cache_dir()                              # embedding cache + FlashRank model files

# ---- Keys / services (backend/.env) ----
GROQ_API_KEY = os.getenv("GROQ_API_KEY")                  # Groq: the LLM-as-a-judge (and the v1-v3 generator)
XAI_API_KEY = os.getenv("XAI_API_KEY")                    # xAI: everything else from v4 on (generator, rewrite, rerank, compress)
XAI_BASE_URL = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")   # use ":memory:" for a throw-away local index
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

# ---- Models (nothing is downloaded: embeddings are API calls) ----
GROQ_LLM_MODEL = "openai/gpt-oss-120b"                     # v1-v3 answer generator (Groq)
XAI_MODEL = os.getenv("XAI_MODEL", "grok-4.7")             # v4 answer generator (xAI). Copy the exact id from grok.com/dashboard/models
XAI_AUX_MODEL = os.getenv("XAI_AUX_MODEL", XAI_MODEL)      # v4 helper calls (query split, rerank, compress). Set a faster Grok model here to cut latency
JUDGE_MODEL = "openai/gpt-oss-120b"                        # DeepEval judge, ALWAYS Groq (keep FIXED for all versions)
JUDGE_THRESHOLD = 0.7
# If Google lists the model as "gemini-embedding-2-preview", set GEMINI_EMBEDDING_2_MODEL in .env.
EMBEDDING_1 = os.getenv("GEMINI_EMBEDDING_1_MODEL", "gemini-embedding-001")
EMBEDDING_2 = os.getenv("GEMINI_EMBEDDING_2_MODEL", "gemini-embedding-2")
EMBED_BATCH = 50
EMBED_PAUSE = float(os.getenv("EMBED_PAUSE", "0.4"))       # seconds between embedding batches (free-tier friendly)

# Reranker: "flashrank" (tiny CPU model, ~4 MB, downloaded once) or "llm" (xAI picks the passages, no download).
# A version can override this with retrieval["reranker"]; RERANKER is the default for older modes.
RERANKER = os.getenv("RERANKER", "flashrank")
FLASHRANK_MODEL = os.getenv("FLASHRANK_MODEL", "ms-marco-TinyBERT-L-2-v2")

# ---- The experiments (v1, v2, v3). 1 token is about 4 characters, so 500 tokens = 2000 chars, 100 tokens = 400 chars.
VERSIONS = {
    "v1": {
        "n": 1, "name": "experiment_v1_baseline", "label": "Baseline",
        "chunking": {"strategy": "static", "chunk_chars": 2000, "overlap_chars": 200},
        "embedding": {"model": EMBEDDING_1, "dim": 768},
        "retrieval": {"mode": "vector", "top_k": 3},
    },
    "v2": {
        "n": 2, "name": "experiment_v2_smaller_chunks", "label": "Smaller chunks (1000 chars), top 4",
        "chunking": {"strategy": "static", "chunk_chars": 1000, "overlap_chars": 150},
        "embedding": {"model": EMBEDDING_1, "dim": 768},
        "retrieval": {"mode": "vector", "top_k": 4},
    },
    "v3": {
        "n": 3, "name": "experiment_v3_section_chunks_dynamic_k", "label": "Section chunks (<=800 chars), dynamic top-k (2 to 4)",
        "chunking": {"strategy": "section", "max_chars": 800, "overlap_chars": 100, "min_chars": 250},
        "embedding": {"model": EMBEDDING_1, "dim": 768},
        "retrieval": {"mode": "vector_dynamic", "fetch_k": 8, "min_k": 2, "top_k": 4, "score_margin": 0.08},
    },
    # v4 keeps v3's chunks and embeddings (so the index is rebuilt from the embedding cache for free) and changes
    # HOW context is chosen: split multi-part questions, dense + BM25 search, LLM rerank, then keep only the
    # sentences that answer the question. Generator is xAI; the judge stays on Groq.
    "v4": {
        "n": 4, "name": "experiment_v4_hybrid_rerank_compress", "label": "Hybrid search + LLM rerank + sentence compression",
        "generator": "xai",
        "chunking": {"strategy": "section", "max_chars": 800, "overlap_chars": 100, "min_chars": 250},
        "embedding": {"model": EMBEDDING_1, "dim": 768},
        "retrieval": {"mode": "hybrid_rerank_compress", "fetch_k": 15, "rerank_pool": 10, "min_k": 1, "top_k": 4,
                      "rerank_cutoff": 0.5, "reranker": "llm", "decompose": True, "max_subqueries": 3,
                      "compress": "llm", "compress_pad": 0},
    },
}

# ---- Evaluation ----
UNANSWERABLE = "unanswerable"
JUDGE_METRICS = ["answer_relevancy", "faithfulness", "context_relevancy", "context_precision", "context_recall", "correctness"]
HIT_K = 3
GENERATORS = {                                              # USD per 1M tokens; verify at groq.com/pricing and the xAI dashboard
    "groq": {"model": GROQ_LLM_MODEL, "price": {"input": 0.15, "output": 0.60}},
    "xai": {"model": XAI_MODEL, "price": {"input": 2.00, "output": 6.00}},      # Grok 4.7 as shown on the xAI models page
}
GENERATOR_PRICE_PER_M = GENERATORS["groq"]["price"]          # kept for older code


def generator_of(version: str) -> str:
    return VERSIONS[version].get("generator", "groq")        # v1-v3 have no "generator" key: they used Groq
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


def paths(version: str) -> dict:
    if version not in VERSIONS:
        raise SystemExit(f"Unknown version {version!r}. Known: {', '.join(VERSIONS)}")
    n = VERSIONS[version]["n"]
    return {
        "dataset": VERSIONS_DIR / "eval_dataset.jsonl",     # ONE dataset shared by all versions
        "results": VERSIONS_DIR / version / f"results{n}.jsonl",
        "evaluated": VERSIONS_DIR / version / f"evaluated_results{n}.jsonl",
        "experiment": VERSIONS_DIR / version / f"experiment_{version}.json",
    }


def agent_module(version: str) -> str:
    return f"app.versions.{version}.RAG_{VERSIONS[version]['n']}.agent"