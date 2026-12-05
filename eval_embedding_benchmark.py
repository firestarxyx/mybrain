"""
Discriminability benchmark: OpenAI text-embedding-3-large (symmetric, current
production setup) vs. qwen3-embedding:0.6b via Ollama (asymmetric-capable,
local) on this project's actual query<->summary retrieval shape.

For each item in embedding_benchmark_data.BENCHMARK_ITEMS, embeds the query
and all 5 candidates (ideal / near_miss / 3 distractors), scores via cosine
similarity, and checks whether `ideal` ranks #1. Three embedding strategies
are compared:

  1. openai: text-embedding-3-large, symmetric (current production setup)
  2. qwen3_plain: qwen3-embedding:0.6b, no instruction prefix (control --
     isolates "different/better model" from "asymmetric instruction")
  3. qwen3_asymmetric: qwen3-embedding:0.6b, WITH the query-side instruction
     prefix it was actually trained to use (document side gets no prefix,
     matching the model's trained query/passage convention)

Also reports per-call latency, since qwen3 is a larger local model than an
API round-trip and embeddings happen far more often than generation calls
in this pipeline (every summary, every query).
"""

import time
import numpy as np
import requests
from openai import OpenAI

from embedding_benchmark_data import BENCHMARK_ITEMS

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
QWEN_MODEL = "qwen3-embedding:0.6b"
GEMMA_MODEL = "embeddinggemma"

# Two instruction-prefix variants to compare head-to-head:
#   - documented: exact wording from Qwen3-embedding's model card retrieval example
#   - custom: a task-specific rewording tailored to this project's domain
#     (personal message history / summaries, not generic "web search")
QWEN_PREFIX_DOCUMENTED = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: "
)
QWEN_PREFIX_CUSTOM = (
    "Instruct: Given a question about a personal message history, retrieve "
    "the summary passage that best answers it\n"
    "Query: "
)

# EmbeddingGemma's documented convention (Google model card): BOTH sides get
# a prefix, unlike Qwen3 where only the query side does. Query side names
# the task; document side uses "title: none" when no title is available.
GEMMA_QUERY_PREFIX = "task: search result | query: "
GEMMA_DOC_PREFIX = "title: none | text: "

openai_client = OpenAI()


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embed_openai(text: str):
    t0 = time.time()
    resp = openai_client.embeddings.create(
        model="text-embedding-3-large", input=text, dimensions=1536
    )
    return resp.data[0].embedding, time.time() - t0


def embed_qwen(text: str):
    t0 = time.time()
    resp = requests.post(OLLAMA_EMBED_URL, json={"model": QWEN_MODEL, "input": text}, timeout=60)
    resp.raise_for_status()
    return resp.json()["embeddings"][0], time.time() - t0


def embed_gemma(text: str):
    t0 = time.time()
    resp = requests.post(OLLAMA_EMBED_URL, json={"model": GEMMA_MODEL, "input": text}, timeout=60)
    resp.raise_for_status()
    return resp.json()["embeddings"][0], time.time() - t0


def run_strategy(strategy: str, items):
    results = []
    total_time = 0.0  # candidate/ingestion-side only -- precomputed at ingest in production
    n_calls = 0
    query_total_time = 0.0  # query-side only -- this IS the real marginal query-time cost
    n_query_calls = 0

    for item in items:
        candidates = {
            "ideal": item["ideal"],
            "near_miss": item["near_miss"],
            "echo_distractor": item["echo_distractor"],
            **{f"distractor_{i}": d for i, d in enumerate(item["distractors"])},
        }

        if strategy == "openai":
            query_emb, qt = embed_openai(item["query"])
            cand_embs = {}
            for k, text in candidates.items():
                cand_embs[k], t = embed_openai(text)
                total_time += t
                n_calls += 1
        elif strategy == "qwen3_plain":
            query_emb, qt = embed_qwen(item["query"])
            cand_embs = {}
            for k, text in candidates.items():
                cand_embs[k], t = embed_qwen(text)
                total_time += t
                n_calls += 1
        elif strategy in ("qwen3_asymmetric_documented", "qwen3_asymmetric_custom"):
            prefix = QWEN_PREFIX_DOCUMENTED if strategy == "qwen3_asymmetric_documented" else QWEN_PREFIX_CUSTOM
            query_emb, qt = embed_qwen(prefix + item["query"])
            cand_embs = {}
            for k, text in candidates.items():
                cand_embs[k], t = embed_qwen(text)  # document side: no prefix
                total_time += t
                n_calls += 1
        elif strategy == "gemma_plain":
            query_emb, qt = embed_gemma(item["query"])
            cand_embs = {}
            for k, text in candidates.items():
                cand_embs[k], t = embed_gemma(text)
                total_time += t
                n_calls += 1
        elif strategy == "gemma_asymmetric":
            query_emb, qt = embed_gemma(GEMMA_QUERY_PREFIX + item["query"])
            cand_embs = {}
            for k, text in candidates.items():
                cand_embs[k], t = embed_gemma(GEMMA_DOC_PREFIX + text)
                total_time += t
                n_calls += 1
        else:
            raise ValueError(strategy)

        query_total_time += qt
        n_query_calls += 1

        scores = {k: cosine(query_emb, emb) for k, emb in cand_embs.items()}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_label = ranked[0][0]
        ideal_rank = [k for k, _ in ranked].index("ideal") + 1
        near_miss_rank = [k for k, _ in ranked].index("near_miss") + 1
        echo_rank = [k for k, _ in ranked].index("echo_distractor") + 1

        results.append({
            "label": item["label"],
            "correct": top_label == "ideal",
            "fooled_by_echo": top_label == "echo_distractor",
            "ideal_rank": ideal_rank,
            "near_miss_rank": near_miss_rank,
            "echo_rank": echo_rank,
            "scores": scores,
        })

    return results, total_time, n_calls, query_total_time, n_query_calls


def summarize(strategy, results, total_time, n_calls, query_total_time, n_query_calls):
    n = len(results)
    correct = sum(1 for r in results if r["correct"])
    fooled_by_echo = sum(1 for r in results if r["fooled_by_echo"])
    avg_ideal_rank = sum(r["ideal_rank"] for r in results) / n
    avg_near_miss_rank = sum(r["near_miss_rank"] for r in results) / n
    avg_echo_rank = sum(r["echo_rank"] for r in results) / n
    avg_candidate_latency = total_time / n_calls
    avg_query_latency = query_total_time / n_query_calls

    print(f"\n{'='*70}\n{strategy}\n{'='*70}")
    print(f"  top-1 accuracy (ideal ranked #1):  {correct}/{n} ({100*correct/n:.0f}%)")
    print(f"  fooled by echo_distractor (ranked #1 instead of ideal): {fooled_by_echo}/{n}")
    print(f"  avg ideal rank (1=best, 6=worst):  {avg_ideal_rank:.2f}")
    print(f"  avg near_miss rank:                 {avg_near_miss_rank:.2f}")
    print(f"  avg echo_distractor rank:            {avg_echo_rank:.2f}")
    print(f"  avg QUERY-side latency (the real marginal query-time cost):   {avg_query_latency*1000:.0f}ms  ({n_query_calls} calls)")
    print(f"  avg candidate-side latency (precomputed at ingest in prod):  {avg_candidate_latency*1000:.0f}ms  ({n_calls} calls, {total_time:.1f}s total)")

    for r in results:
        status = "OK" if r["correct"] else ("ECHO-FOOLED" if r["fooled_by_echo"] else "MISS")
        print(f"    [{status}] {r['label']}: ideal_rank={r['ideal_rank']} near_miss_rank={r['near_miss_rank']} echo_rank={r['echo_rank']}")


if __name__ == "__main__":
    for strategy in (
        "openai",
        "qwen3_plain",
        "qwen3_asymmetric_documented",
        "qwen3_asymmetric_custom",
        "gemma_plain",
        "gemma_asymmetric",
    ):
        results, total_time, n_calls, query_total_time, n_query_calls = run_strategy(strategy, BENCHMARK_ITEMS)
        summarize(strategy, results, total_time, n_calls, query_total_time, n_query_calls)
