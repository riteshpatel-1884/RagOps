// c(mean, lo, hi) = value with 95% bootstrap CI, p(v) = plain value
const c = (v, lo, hi) => ({ v, lo, hi });
const p = (v) => ({ v });

// Everything here is a record of what was run and what was measured. To add a version, append one entry to
// VERSIONS and one value to every metric in SECTIONS (same order).
export const DATASET = {
  pdf: "Asterion_Employee_Handbook.pdf",
  pages: 27,
  total: 105,
  answerable: 85,
  unanswerable: 20,
  judged: 43,
};

export const VERSIONS = [
  {
    id: "v1",
    tag: "Baseline",
    change: "Starting point: static character splitting, page-sized chunks, plain vector search.",
    effect:
      "Finds the right page and never invents answers, but every chunk is a page of mostly unrelated text (context relevancy 0.11), and questions that need facts from two places fail most often (multi-hop false refusal 20%).",
    // [label, value] rows shown on the version card, in pipeline order
    pipeline: [
      ["Corpus", "Asterion_Employee_Handbook.pdf (27 pages, 502 text blocks after removing repeated headers, footers and page numbers)"],
      ["Chunking", "Static character splitting (LangChain RecursiveCharacterTextSplitter): 2,000 characters (about 500 tokens), 200 overlap"],
      ["Chunks", "41 chunks, median 1,801 characters, max 1,996 (roughly one page each)"],
      ["Embedding", "gemini-embedding-001, 768 dimensions, L2-normalised, cached locally"],
      ["Vector store", "Qdrant Cloud, cosine distance, one collection per version (asterion_v1_cfef5bded2, 41 points)"],
      ["Retrieval", "Dense vector search, top 3 chunks. No reranker, no keyword search"],
      ["Generator", "Groq openai/gpt-oss-120b, temperature 0, streamed. Answers only from the chunks, cites [p. N], says \"I could not find this in the handbook.\" when the answer is missing"],
      ["Judge", "DeepEval with Groq openai/gpt-oss-120b as judge (6 metrics), correctness via GEval with threshold 0.7"],
      ["Questions", "105 (40 single fact, 25 multi-part, 20 multi-hop, 20 unanswerable). Judge metrics on 43 of the 85 answerable (every 2nd); other metrics on all 105"],
    ],
    config: `"v1": {
  "chunking":  {"strategy": "static", "chunk_chars": 2000, "overlap_chars": 200},
  "embedding": {"model": "gemini-embedding-001", "dim": 768},
  "retrieval": {"mode": "vector", "top_k": 3}
}

python -m app.versions.cli run v1
python -m app.versions.cli judge v1 --every 2 --sleep 10
python -m app.versions.cli summary v1
python -m app.versions.cli save v1`,
    byType: [
      { label: "Single fact", n: 40, hit: 0.95, fr: 0.0, corr: 0.94 },
      { label: "Multi-part", n: 25, hit: 0.96, fr: 0.04, corr: 0.92 },
      { label: "Multi-hop", n: 20, hit: 0.95, fr: 0.2, corr: 0.75 },
    ],
  },
  {
    id: "v2",
    tag: "Smaller chunks",
    change: "Only two settings changed: chunk size 2,000 to 1,000 characters, and top 3 to top 4 chunks. Embedding, vector search, generator, judge and questions are identical to v1.",
    effect:
      "Each chunk carries less unrelated text and one more chunk is sent, so questions that need two facts are answered more often: false refusal fell from 5.9% to 2.4% and multi-hop false refusal from 20% to 10%. Context recall reached 1.00 and cost fell 12%. Most differences are inside the confidence intervals, so read them as a consistent trend, not proof.",
    pipeline: [
      ["Corpus", "Asterion_Employee_Handbook.pdf (same as v1)"],
      ["Chunking", "Static character splitting: 1,000 characters (about 250 tokens), 150 overlap"],
      ["Chunks", "70 chunks, median 817 characters, max 992"],
      ["Embedding", "gemini-embedding-001, 768 dimensions (same as v1)"],
      ["Vector store", "Qdrant Cloud, cosine distance (collection asterion_v2_ead2fd666b, 70 points)"],
      ["Retrieval", "Dense vector search, top 4 chunks. No reranker, no keyword search"],
      ["Generator", "Groq openai/gpt-oss-120b, temperature 0 (same as v1)"],
      ["Judge", "DeepEval with Groq openai/gpt-oss-120b (same as v1)"],
      ["Questions", "Same 105 questions. Judge metrics on the same 43 answerable questions as v1"],
    ],
    config: `"v2": {
  "chunking":  {"strategy": "static", "chunk_chars": 1000, "overlap_chars": 150},
  "embedding": {"model": "gemini-embedding-001", "dim": 768},
  "retrieval": {"mode": "vector", "top_k": 4}
}

python -m app.versions.cli run v2
python -m app.versions.cli judge v2 --every 2 --sleep 10
python -m app.versions.cli summary v2
python -m app.versions.cli save v2`,
    byType: [
      { label: "Single fact", n: 40, hit: 0.95, fr: 0.0, corr: 0.9 },
      { label: "Multi-part", n: 25, hit: 0.96, fr: 0.0, corr: 1.0 },
      { label: "Multi-hop", n: 20, hit: 0.95, fr: 0.1, corr: 0.84 },
    ],
  },
  {
    id: "v3",
    tag: "Section chunks, dynamic top-k",
    change: "Chunking and retrieval both changed from v2: chunks follow the handbook's own sections (with the section path added to what gets embedded), and the number of chunks sent varies from 2 to 4 by how close the scores are. Embedding, generator, judge and questions are the same as v1 and v2.",
    effect:
      "Only about 1,470 characters reach the LLM on average (v1 about 4,170, v2 about 3,030). Context relevancy more than doubled to 0.27 and cost fell 34% against v1, while correctness stayed level (0.91). Multi-hop questions are still the weak spot (false refusal 15%).",
    pipeline: [
      ["Corpus", "Asterion_Employee_Handbook.pdf (same as v1 and v2)"],
      ["Chunking", "One chunk per handbook sub-section. Sections over 800 characters are split (100 overlap, table rows and paragraphs kept whole); sections under 250 characters are merged into the next one in the same chapter"],
      ["Chunks", "124 chunks, median 347 characters, max 795, across 24 chapters"],
      ["Embedded text", "Each chunk is embedded together with its section path (for example \"3. About Asterion Digital Systems > 3.5 Operating principles\"), so a short chunk still knows where it belongs. The LLM reads the chunk text itself"],
      ["Embedding", "gemini-embedding-001, 768 dimensions (same as v1 and v2)"],
      ["Vector store", "Qdrant Cloud, cosine distance, one collection per version"],
      ["Retrieval", "Dense search for the 8 closest chunks, then keep the best one plus every chunk scoring within 0.08 of it, at least 2 and at most 4. Averages 3.1 chunks (2 chunks on 42 questions, 3 on 13, 4 on 50)"],
      ["Generator", "Groq openai/gpt-oss-120b, temperature 0 (same as v1 and v2). About 511 input and 147 output tokens per query"],
      ["Judge", "DeepEval with Groq openai/gpt-oss-120b (same as v1 and v2)"],
      ["Questions", "Same 105 questions. Judge metrics on the same 43 answerable questions as v1 and v2"],
    ],
    config: `"v3": {
  "chunking":  {"strategy": "section", "max_chars": 800, "overlap_chars": 100, "min_chars": 250},
  "embedding": {"model": "gemini-embedding-001", "dim": 768},
  "retrieval": {"mode": "vector_dynamic", "fetch_k": 8, "min_k": 2, "top_k": 4, "score_margin": 0.08}
}

python -m app.versions.cli run v3
python -m app.versions.cli judge v3 --every 2 --sleep 10
python -m app.versions.cli summary v3
python -m app.versions.cli save v3`,
    byType: [
      { label: "Single fact", n: 40, hit: 0.97, fr: 0.0, corr: 0.91 },
      { label: "Multi-part", n: 25, hit: 1.0, fr: 0.0, corr: 0.99 },
      { label: "Multi-hop", n: 20, hit: 0.95, fr: 0.15, corr: 0.8 },
    ],
  },
  {
    id: "v4",
    tag: "Hybrid search, LLM rerank, sentence compression",
    change:
      "Retrieval was rebuilt on top of v3's chunks and embeddings: multi-part questions are split into search queries, dense and keyword (BM25) search are fused, an LLM keeps only the chunks needed, and a second LLM step keeps only the sentences that answer the question. The generator also changed from Groq to xAI Grok. The judge is unchanged (Groq).",
    effect:
      "Context relevancy rose from 0.27 to 0.83 (interval 0.73 to 0.91, no overlap with v3's 0.20 to 0.35), while context precision and recall are both 1.00, so the shorter context still holds all the evidence. Correctness is 0.86 against v3's 0.91, which is inside the noise; multi-hop false refusal is unchanged at 15%. The price is speed and cost: about 24 s per answer and $0.0134 per query (roughly 80 times v3), because a reasoning model runs three helper steps before it answers.",
    pipeline: [
      ["Corpus", "Asterion_Employee_Handbook.pdf (same as v1 to v3)"],
      ["Chunking", "Same as v3: one chunk per handbook sub-section, sections over 800 characters split (100 overlap), sections under 250 characters merged"],
      ["Chunks", "124 chunks, median 347 characters, max 795 (same as v3)"],
      ["Embedding", "gemini-embedding-001, 768 dimensions (same as v1 to v3), section path embedded with each chunk"],
      ["Vector store", "Qdrant Cloud, cosine distance (collection asterion_v4_dba207357b, 124 points)"],
      ["Query split", "An LLM step splits a multi-part question into up to 3 short search queries (the original question is always searched too). Single-part questions are searched as they are"],
      ["Search", "For every query: 15 chunks by dense vector search and 15 by BM25 keyword search, fused with reciprocal rank fusion. The best 10 chunks go to the reranker"],
      ["Rerank", "An LLM step keeps only the chunks needed to answer, at most 4 and at least 1. If that step fails, the top 4 from search are used"],
      ["Compression", "Chunks are split into sentences and table rows, and an LLM step keeps only the sentences needed for the answer, as verbatim text. If it returns nothing usable, the full chunks are sent. Applied to 86 of 105 questions: all 65 single-fact and multi-part, 18 of 20 multi-hop, and 3 of 20 unanswerable (for the other unanswerable questions nothing was kept, so full chunks went through)"],
      ["Generator", "xAI grok-4.7, temperature 0, streamed. Same prompt as v1 to v3: answers only from the context, cites [p. N], says \"I could not find this in the handbook.\" when the answer is missing. The helper steps use the same model"],
      ["Judge", "DeepEval with Groq openai/gpt-oss-120b as judge (same as v1 to v3), so the judge is a different model from the generator"],
      ["Questions", "Same 105 questions. Judge metrics on the same 43 answerable questions as v1 to v3. 1 of 105 questions needed a longer helper timeout and was re-run"],
    ],
    config: `"v4": {
  "generator": "xai",
  "chunking":  {"strategy": "section", "max_chars": 800, "overlap_chars": 100, "min_chars": 250},
  "embedding": {"model": "gemini-embedding-001", "dim": 768},
  "retrieval": {"mode": "hybrid_rerank_compress", "fetch_k": 15, "rerank_pool": 10, "min_k": 1, "top_k": 4,
                "rerank_cutoff": 0.5, "reranker": "llm", "decompose": true, "max_subqueries": 3,
                "compress": "llm", "compress_pad": 0}
}

python -m app.versions.cli check-llm
python -m app.versions.cli run v4 --sleep 3
python -m app.versions.cli judge v4 --every 2 --sleep 10
python -m app.versions.cli summary v4
python -m app.versions.cli save v4`,
    byType: [
      { label: "Single fact", n: 40, hit: 1.0, fr: 0.03, corr: 0.83 },
      { label: "Multi-part", n: 25, hit: 1.0, fr: 0.0, corr: 0.98 },
      { label: "Multi-hop", n: 20, hit: 1.0, fr: 0.15, corr: 0.78 },
    ],
  },
];

// better: "up" = higher is better, "down" = lower is better
// fmt: score | cost | ms
export const SECTIONS = [
  {
    id: "quality",
    title: "Answer and context quality",
    note: "DeepEval judge on 43 answerable questions. Mean with 95% CI",
    metrics: [
      { label: "Answer correctness", better: "up", fmt: "score", values: [c(0.893, 0.802, 0.967), c(0.914, 0.847, 0.965), c(0.907, 0.84, 0.963), c(0.86, 0.777, 0.928)] },
      { label: "Faithfulness", better: "up", fmt: "score", values: [c(1.0, 1.0, 1.0), c(0.996, 0.988, 1.0), c(1.0, 1.0, 1.0), c(1.0, 1.0, 1.0)] },
      { label: "Answer relevancy", better: "up", fmt: "score", values: [c(0.989, 0.969, 1.0), c(0.993, 0.982, 1.0), c(0.977, 0.938, 1.0), c(0.959, 0.913, 0.994)] },
      { label: "Context precision", better: "up", fmt: "score", values: [c(0.915, 0.849, 0.973), c(0.906, 0.839, 0.961), c(0.947, 0.897, 0.984), c(1.0, 1.0, 1.0)] },
      { label: "Context recall", better: "up", fmt: "score", values: [c(0.977, 0.93, 1.0), c(1.0, 1.0, 1.0), c(0.977, 0.93, 1.0), c(1.0, 1.0, 1.0)] },
      { label: "Context relevancy", better: "up", fmt: "score", values: [c(0.107, 0.075, 0.146), c(0.146, 0.107, 0.192), c(0.267, 0.196, 0.348), c(0.832, 0.73, 0.913)] },
    ],
  },
  {
    id: "retrieval",
    title: "Retrieval and reliability",
    note: "Judge-free, all 105 questions. Hit rate and false refusal use the 85 answerable, hallucination and abstention the 20 unanswerable",
    metrics: [
      { label: "Hit rate @3", better: "up", fmt: "score", values: [c(0.953, 0.906, 0.988), c(0.953, 0.906, 0.988), c(0.976, 0.941, 1.0), c(1.0, 1.0, 1.0)] },
      { label: "False refusal rate", better: "down", fmt: "score", values: [c(0.059, 0.012, 0.118), c(0.024, 0.0, 0.059), c(0.035, 0.0, 0.082), c(0.047, 0.012, 0.094)] },
      { label: "Hallucination rate", better: "down", fmt: "score", values: [c(0.0, 0.0, 0.0), c(0.0, 0.0, 0.0), c(0.0, 0.0, 0.0), c(0.0, 0.0, 0.0)] },
      { label: "Abstention accuracy", better: "up", fmt: "score", values: [c(1.0, 1.0, 1.0), c(1.0, 1.0, 1.0), c(1.0, 1.0, 1.0), c(1.0, 1.0, 1.0)] },
    ],
  },
  {
    id: "latency",
    title: "Latency",
    note: "v1 to v3 were measured on different days and Groq and Gemini load changes a lot, so do not read the gaps between them as an effect of the setup. v4 runs on xAI Grok and makes three helper calls before answering, so its much higher latency is a real cost of that pipeline (and of using a reasoning model for every step), not just load",
    metrics: [
      { label: "Retrieval time (p50)", better: "down", fmt: "ms", noCompare: true, values: [p(2724), p(651), p(368), p(21120)] },
      { label: "Time to first token (p50)", better: "down", fmt: "ms", noCompare: true, values: [p(7166), p(3469), p(965), p(23898)] },
      { label: "Time to first token (p95)", better: "down", fmt: "ms", noCompare: true, values: [p(10622), p(6774), p(3757), p(59123)] },
      { label: "Total time (p50)", better: "down", fmt: "ms", noCompare: true, values: [p(7398), p(3538), p(1072), p(23981)] },
      { label: "Total time (p95)", better: "down", fmt: "ms", noCompare: true, values: [p(10726), p(7261), p(3776), p(59135)] },
    ],
  },
  {
    id: "cost",
    title: "Cost",
    note: "v1 to v3: Groq gpt-oss-120b list price ($0.15 per 1M input, $0.60 per 1M output tokens). v4: xAI grok-4.7 ($2.00 input, $6.00 output per 1M tokens), counting the three helper calls as well as the answer. The Groq judge is not included. Lower is better",
    metrics: [
      { label: "Average cost / query", better: "down", fmt: "cost", sub: "$0.25 (v1) to $13.41 (v4) per 1,000 queries", values: [p(0.000249), p(0.000220), p(0.000165), p(0.013406)] },
    ],
  },
];

export const NOTES = [
  "105 questions over one document (the 27-page Asterion employee handbook): 40 single fact, 25 multi-part, 20 multi-hop, 20 unanswerable. Every expected answer has verbatim evidence from a specific page. CI = 95% bootstrap interval.",
  "Judge metrics (correctness, faithfulness, relevancy, context precision, recall and relevancy) were run on the same 43 of the 85 answerable questions (every second one) for every version, to stay within Groq's free limits. With n=43 the intervals are about plus or minus 0.1, so most differences in correctness are inside the noise.",
  "Answer correctness is level across the four versions (0.89, 0.91, 0.91, 0.86). v4's 0.86 is lower than v3's 0.91 but the intervals overlap heavily, so it is not a reliable drop. The gains are elsewhere: v2 lowered false refusals (5.9% to 2.4%) and lifted multi-hop correctness (0.75 to 0.84); v3 sends far less text for the same correctness; v4 sends only the answering sentences while keeping all the evidence.",
  "Context relevancy rose from 0.11 (v1) to 0.15 (v2) to 0.27 (v3) to 0.83 (v4). v4's interval (0.73 to 0.91) does not overlap v3's (0.20 to 0.35), so that gain is real. The metric is the share of retrieved statements that are relevant, so it rises as less unrelated text is sent; v4's sentence compression targets exactly that, and context recall stayed at 1.00, so the evidence was not cut out.",
  "v4 changed two things at once: the retrieval pipeline and the generator (Groq to xAI Grok). Nothing here separates the two, so the context-relevancy gain is credited to compression because it is what that metric measures, but the effect on correctness and latency cannot be attributed to one or the other.",
  "Cost per query went from $0.000249 (v1) to $0.000220 (v2) to $0.000165 (v3) to $0.013406 (v4). v4 is about 80 times v3: Grok costs more per token than Groq, and each question makes up to four model calls (query split, rerank, compression, answer). Mean time to first token rose from about 1 second to about 24 seconds for the same reason, which is too slow for an interactive app as it stands.",
  "Hit rate @3 looks only at the first 3 retrieved chunks. v2 retrieves 4 and v3 retrieves 2 to 4, so the metric understates v2 and slightly shortchanges v3's fourth chunk. For v4 it is measured on the compressed text, so 1.00 means the evidence sentence survived compression, which is a stricter test than for v1 to v3.",
  "A FlashRank reranking step was tested offline (no LLM) and not kept: with 1,000-character chunks it lowered the share of multi-evidence questions where every needed fact was retrieved (0.775 vs 0.875 for plain vector search). v4 reranks with an LLM instead, which was not tested in that offline check.",
  "Faithfulness is about 1.0 because the model stays inside the retrieved text. It cannot tell you the retrieval was right; correctness and hit rate do.",
  "Hallucination is 0% and abstention accuracy 100% for all four versions: all 20 unanswerable questions were answered with \"I could not find this in the handbook.\"",
  "Remaining weak spot: multi-hop questions that need rows from different parts of the employee directory (for example a person and their manager). v4's query splitting did not change multi-hop false refusal (15% in v3 and v4), so this is the next thing to look at.",
];