"""Retrieval strategies and the pipeline factory.

  vector         : dense search, top_k                                    (v1)
  vector_dynamic : dense search fetch_k, keep hits within score_margin of the
                   best one, at least min_k and at most top_k chunks        (v3)
  vector_rerank  : dense search fetch_k, rerank, keep top_k               (v2)
  hybrid_rerank  : dense + BM25 fused with RRF, child -> parent, rerank   (experiment)
  hybrid_rerank_compress : (v4) split multi-part questions, dense + BM25 per
                   query fused with RRF, rerank (LLM or FlashRank) with a score
                   cutoff, then keep only the sentences that answer the question

Debug mode:
  - Inspect dense retrieval results.
  - Inspect child and parent context sizes.
  - Inspect reranking results.
  - Inspect exact final context sent to the LLM.
"""

import re
import time

from .config import VERSIONS
from .compress import compress, decompose
from .corpus import describe, make_chunks
from .embeddings import get_embedder
from .rerank import get_reranker
from .vectorstore import build_index, dense_search

TOKEN = re.compile(r"[a-z0-9₹@._]+", re.IGNORECASE)


def _tok(text):
    return TOKEN.findall(text.lower())


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion of several ranked lists of ids."""
    score = {}

    for ranking in rankings:
        for rank, i in enumerate(ranking):
            score[i] = score.get(i, 0.0) + 1.0 / (k + rank + 1)

    return [
        i for i, _ in sorted(
            score.items(),
            key=lambda x: -x[1]
        )
    ]


def select_dynamic(hits, min_k, max_k, margin):
    """hits = [(chunk_index, score)] best first. Keep the best hit, then every hit whose score is within
    `margin` of it, but never fewer than min_k nor more than max_k chunks."""
    if not hits:
        return []
    best = hits[0][1]
    keep = [i for i, sc in hits if best - sc <= margin]
    if len(keep) < min_k:
        keep = [i for i, _ in hits[:min_k]]
    return keep[:max_k]


class Retriever:

    def __init__(self, version, spec, chunks, collection, embedder):
        self.version = version
        self.spec = spec
        self.chunks = chunks
        self.collection = collection
        self.embedder = embedder

        self.mode = spec["retrieval"]["mode"]

        rspec = spec["retrieval"]

        self.reranker = (
            get_reranker(rspec.get("reranker"), rspec.get("flashrank_model"))
            if "rerank" in self.mode
            else None
        )

        self.bm25 = None

        if self.mode in ("hybrid_rerank", "hybrid_rerank_compress"):
            from rank_bm25 import BM25Okapi

            self.bm25 = BM25Okapi(
                [_tok(c["text"]) for c in chunks]
            )

    def _context(self, chunk):
        """Context passed to the LLM."""

        return {
            "text": chunk.get("parent_text") or chunk["text"],
            "page": chunk["page"],
            "source": chunk["source"],
            "section": chunk.get("section", "")
        }

    # --------------------------------------------------
    # V4: split -> hybrid search -> rerank + cutoff -> compress
    # --------------------------------------------------

    def _retrieve_v4(self, question, debug=False):
        r = self.spec["retrieval"]
        timings = {}
        usage = {}                                      # tokens spent by the helper calls (counted in the cost)

        # 1. split multi-part questions into search queries (the original question is always first)
        t0 = time.perf_counter()
        if r.get("decompose"):
            queries = decompose(question, r.get("max_subqueries", 3), usage)
        else:
            queries = [question]
        timings["decompose_ms"] = (time.perf_counter() - t0) * 1000
        timings["queries"] = queries

        # 2. dense + BM25 for every query, fused with RRF
        t0 = time.perf_counter()
        fetch = r.get("fetch_k", 15)
        rankings = []
        for q in queries:
            qvec = self.embedder.embed_query(q)
            rankings.append([i for i, _ in dense_search(self.collection, qvec, fetch)])
            scores = self.bm25.get_scores(_tok(q))
            rankings.append(sorted(range(len(scores)), key=lambda i: -scores[i])[:fetch])
        candidates = rrf(rankings)
        timings["search_ms"] = (time.perf_counter() - t0) * 1000

        pool_idx, seen = [], set()
        for i in candidates:
            key = self.chunks[i].get("parent_id") or i
            if key in seen:
                continue
            seen.add(key)
            pool_idx.append(i)
            if len(pool_idx) >= r.get("rerank_pool", 10):
                break
        pool = [self._context(self.chunks[i]) for i in pool_idx]

        question_block = f"Question: {question}"
        if len(queries) > 1:
            question_block += "\nThe question needs these facts:\n" + "\n".join(f"- {q}" for q in queries[1:])

        # 3. rerank, then keep what is within rerank_cutoff of the best (min_k .. top_k)
        t0 = time.perf_counter()
        order = self.reranker.rerank(question_block, [c["text"] for c in pool], usage)
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000
        top = order[0][1] if order else 0.0
        if top > 0:
            keep = [i for i, sc in order if sc >= top * r.get("rerank_cutoff", 0.5)]
        else:                                            # reranker failed or chose nothing: fall back to the search order
            keep = [i for i, _ in order[:r["top_k"]]]
        if len(keep) < r.get("min_k", 1):
            keep = [i for i, _ in order[:r.get("min_k", 1)]]
        keep = keep[:r["top_k"]]
        contexts = [pool[i] for i in keep]

        # 4. keep only the sentences that answer the question
        info = {"compressed": False, "chars_before": sum(len(c["text"]) for c in contexts)}
        if r.get("compress") == "llm" and contexts:
            t0 = time.perf_counter()
            contexts, info = compress(question_block, contexts, r.get("compress_pad", 0), usage)
            timings["compress_ms"] = (time.perf_counter() - t0) * 1000
        timings.update({"pool": len(pool), "kept_chunks": len(keep), **info, **usage})

        if debug:
            print(f"\nQUERIES: {queries}")
            print(f"POOL {len(pool)} -> KEPT {len(keep)} chunks -> {info}")
            for rank, c in enumerate(contexts, start=1):
                print(f"\n--- Context {rank} (p.{c['page']}, {len(c['text'])} chars) ---\n{c['text']}")
            self._debug_summary(contexts)

        return contexts, timings

    # --------------------------------------------------
    # DEBUG HELPER
    # --------------------------------------------------

    def _debug_chunk(
        self,
        label,
        chunk,
        rank=None,
        score=None,
        index=None
    ):
        """Print chunk information for retrieval analysis."""

        child_text = chunk.get("text", "")
        parent_text = chunk.get("parent_text") or child_text

        print("\n" + "-" * 90)

        print(f"{label}")

        if rank is not None:
            print(f"Rank          : {rank}")

        if index is not None:
            print(f"Chunk index   : {index}")

        print(f"Chunk ID      : {chunk.get('id', 'unknown')}")
        print(f"Parent ID     : {chunk.get('parent_id', 'N/A')}")
        print(f"Page          : {chunk.get('page', 'unknown')}")
        print(f"Source        : {chunk.get('source', 'unknown')}")

        if score is not None:
            print(f"Score         : {score}")

        print(f"Child chars   : {len(child_text)}")
        print(f"Context chars : {len(parent_text)}")

        print(f"Child tokens  : {len(_tok(child_text))}")
        print(f"Context tokens: {len(_tok(parent_text))}")

        print("\n--- ACTUAL CONTEXT SENT TO LLM ---")
        print(parent_text)

        print("-" * 90)

    # --------------------------------------------------
    # RETRIEVAL
    # --------------------------------------------------

    def retrieve(self, question, debug=False):

        if self.mode == "hybrid_rerank_compress":
            return self._retrieve_v4(question, debug)

        r = self.spec["retrieval"]
        timings = {}

        if debug:
            print("\n" + "=" * 100)
            print(f"VERSION       : {self.version}")
            print(f"QUESTION      : {question}")
            print(f"MODE          : {self.mode}")
            print(f"TOP K         : {r['top_k']}")
            print(f"COLLECTION    : {self.collection}")
            print("=" * 100)

        # ----------------------------------------------
        # 1. Query embedding
        # ----------------------------------------------

        t0 = time.perf_counter()

        qvec = self.embedder.embed_query(question)

        timings["embed_ms"] = (
            time.perf_counter() - t0
        ) * 1000

        # ----------------------------------------------
        # 2. Dense retrieval
        # ----------------------------------------------

        t0 = time.perf_counter()

        fetch = r.get("fetch_k", r["top_k"])

        dense_hits = dense_search(
            self.collection,
            qvec,
            fetch
        )

        dense = [i for i, _ in dense_hits]

        if debug:
            print("\n\n### STEP 1: DENSE RETRIEVAL")
            print(f"Retrieved candidates: {len(dense_hits)}")

            for rank, (idx, score) in enumerate(
                dense_hits,
                start=1
            ):
                self._debug_chunk(
                    label="DENSE RESULT",
                    chunk=self.chunks[idx],
                    rank=rank,
                    score=round(score, 5),
                    index=idx
                )

        # ----------------------------------------------
        # 3. V1: Vector retrieval only
        # ----------------------------------------------

        if self.mode == "vector":

            ranked = dense[:r["top_k"]]

            contexts = [
                self._context(self.chunks[i])
                for i in ranked
            ]

            timings["search_ms"] = (
                time.perf_counter() - t0
            ) * 1000

            if debug:
                print("\n\n### STEP 2: FINAL CONTEXT")

                for rank, idx in enumerate(
                    ranked,
                    start=1
                ):
                    self._debug_chunk(
                        label="FINAL CONTEXT",
                        chunk=self.chunks[idx],
                        rank=rank,
                        index=idx
                    )

                self._debug_summary(contexts)

            return contexts, timings

        # ----------------------------------------------
        # 3b. V3: dynamic top-k (send only what is close to the best hit)
        # ----------------------------------------------

        if self.mode == "vector_dynamic":

            ranked = select_dynamic(
                dense_hits,
                min_k=r.get("min_k", 1),
                max_k=r["top_k"],
                margin=r.get("score_margin", 0.05)
            )

            contexts = [
                self._context(self.chunks[i])
                for i in ranked
            ]

            timings["search_ms"] = (
                time.perf_counter() - t0
            ) * 1000

            if debug:
                print("\n\n### STEP 2: DYNAMIC TOP-K")
                for rank, (idx, score) in enumerate(dense_hits, start=1):
                    kept = "KEPT   " if idx in ranked else "dropped"
                    print(f"{kept} rank {rank} score {score:.4f} chunk {idx} ({len(self.chunks[idx]['text'])} chars)")
                self._debug_summary(contexts)

            return contexts, timings

        # ----------------------------------------------
        # 4. V3: Hybrid retrieval
        # ----------------------------------------------

        if self.mode == "hybrid_rerank":

            scores = self.bm25.get_scores(
                _tok(question)
            )

            sparse = sorted(
                range(len(scores)),
                key=lambda i: -scores[i]
            )[:fetch]

            candidates = rrf([
                dense,
                sparse
            ])

            if debug:
                print("\n\n### STEP 2: HYBRID RETRIEVAL")
                print(f"Dense candidates : {len(dense)}")
                print(f"Sparse candidates: {len(sparse)}")
                print(f"Fused candidates : {len(candidates)}")

        # ----------------------------------------------
        # 5. V2: Dense retrieval candidates
        # ----------------------------------------------

        else:
            candidates = dense

        # ----------------------------------------------
        # 6. Build reranking pool
        # ----------------------------------------------

        pool = []
        seen = set()

        for i in candidates:

            chunk = self.chunks[i]

            key = chunk.get("parent_id") or i

            # Avoid duplicate parents
            if key in seen:
                continue

            seen.add(key)

            pool.append(
                self._context(chunk)
            )

            if len(pool) >= r.get(
                "rerank_pool",
                fetch
            ):
                break

        if debug:
            print("\n\n### STEP 3: RERANKING POOL")

            for rank, context in enumerate(
                pool,
                start=1
            ):
                print(f"\nPool rank: {rank}")
                print(f"Source: {context['source']}")
                print(f"Page: {context['page']}")
                print(f"Characters: {len(context['text'])}")
                print(f"Tokens: {len(_tok(context['text']))}")
                print(context["text"])

        timings["search_ms"] = (
            time.perf_counter() - t0
        ) * 1000

        # ----------------------------------------------
        # 7. Reranking
        # ----------------------------------------------

        t0 = time.perf_counter()

        order = self.reranker.rerank(
            question,
            [c["text"] for c in pool]
        )

        timings["rerank_ms"] = (
            time.perf_counter() - t0
        ) * 1000

        # ----------------------------------------------
        # 8. Reranking inspection
        # ----------------------------------------------

        if debug:
            print("\n\n### STEP 4: RERANKING RESULTS")

            for rank, (idx, score) in enumerate(
                order,
                start=1
            ):
                context = pool[idx]

                print("\n" + "-" * 80)
                print(f"Reranked position: {rank}")
                print(f"Original pool index: {idx}")
                print(f"Rerank score: {score}")
                print(f"Characters: {len(context['text'])}")
                print(f"Tokens: {len(_tok(context['text']))}")
                print(context["text"])

        # ----------------------------------------------
        # 9. Final contexts
        # ----------------------------------------------

        final_order = order[:r["top_k"]]

        final_contexts = [
            pool[i]
            for i, _ in final_order
        ]

        if debug:
            print("\n\n### STEP 5: FINAL CONTEXT SENT TO LLM")

            for rank, (idx, score) in enumerate(
                final_order,
                start=1
            ):
                context = pool[idx]

                print("\n" + "-" * 80)
                print(f"Final rank: {rank}")
                print(f"Rerank score: {score}")
                print(f"Source: {context['source']}")
                print(f"Page: {context['page']}")
                print(f"Characters: {len(context['text'])}")
                print(f"Tokens: {len(_tok(context['text']))}")
                print("\nCONTENT:")
                print(context["text"])

            self._debug_summary(final_contexts)

        return final_contexts, timings

    # --------------------------------------------------
    # FINAL CONTEXT SUMMARY
    # --------------------------------------------------

    def _debug_summary(self, contexts):

        total_chars = sum(
            len(c["text"])
            for c in contexts
        )

        total_tokens = sum(
            len(_tok(c["text"]))
            for c in contexts
        )

        print("\n\n### CONTEXT SUMMARY")

        print(f"Number of contexts : {len(contexts)}")
        print(f"Total characters  : {total_chars}")
        print(f"Approx. tokens    : {total_tokens}")

        if contexts:
            print(
                f"Average chars     : "
                f"{total_chars / len(contexts):.0f}"
            )

            print(
                f"Average tokens    : "
                f"{total_tokens / len(contexts):.0f}"
            )

        print("=" * 100)


# ------------------------------------------------------
# PIPELINE FACTORY
# ------------------------------------------------------

def build_pipeline(version: str) -> Retriever:

    spec = VERSIONS[version]

    embedder = get_embedder(
        spec["embedding"]["model"],
        spec["embedding"]["dim"]
    )

    chunks = make_chunks(
        spec,
        embedder
    )

    print(
        f"{version}: {describe(chunks)} "
        f"| {spec['chunking']['strategy']} "
        f"| {spec['embedding']['model']} "
        f"| {spec['retrieval']['mode']} "
        f"top_k={spec['retrieval']['top_k']}"
    )

    collection = build_index(
        version,
        spec,
        chunks,
        embedder
    )

    return Retriever(
        version,
        spec,
        chunks,
        collection,
        embedder
    )