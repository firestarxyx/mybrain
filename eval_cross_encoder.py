"""
Cross-encoder rerank evaluation: does scoring [query, candidate] pairs
directly (instead of comparing separately-embedded vectors via cosine)
fix the echo_distractor failure mode found in eval_embedding_benchmark.py?

Reuses the same 24-item benchmark (embedding_benchmark_data.py) so results
are directly comparable to the bi-encoder cosine numbers already measured.
No vectors, no stored embeddings -- each (query, candidate) pair gets its
own forward pass through the cross-encoder, which only makes sense for a
small shortlist (here: 6 candidates per item), not a full-corpus scan.
"""

import time
import numpy as np
from sentence_transformers import CrossEncoder
from transformers import AutoModel

from embedding_benchmark_data import BENCHMARK_ITEMS
from qwen3_reranker import Qwen3Reranker

MODELS = [
    "cross-encoder/ms-marco-TinyBERT-L2-v2",
    "BAAI/bge-reranker-v2-m3",
    "Qwen/Qwen3-Reranker-0.6B",
    "zeroentropy/zerank-1-small",
    "jinaai/jina-reranker-v3",
]

# Qwen3-Reranker is a causal LM, not a sentence-transformers CrossEncoder
# checkpoint -- it needs the custom yes/no-logit scoring wrapper instead.
QWEN3_RERANKER_MODELS = {"Qwen/Qwen3-Reranker-0.6B"}
# zerank-1-small ships custom remote code that monkey-patches
# CrossEncoder.predict globally -- still loadable via the normal CrossEncoder
# constructor with trust_remote_code=True.
TRUST_REMOTE_CODE_MODELS = {"zeroentropy/zerank-1-small"}
# jina-reranker-v3 is listwise: one forward pass scores the query against
# ALL candidates at once (via AutoModel.rerank()), unlike every other model
# here which scores one [query, candidate] pair per forward pass.
LISTWISE_MODELS = {"jinaai/jina-reranker-v3"}
# NOTE: cross-encoder/ms-marco-MiniLM-L-6-v2 produces NaN scores on this
# machine (reproduced across a clean re-download, a transformers version
# downgrade, and a fresh HF cache dir -- isolated to this specific model,
# since ms-marco-TinyBERT-L2-v2 scores correctly in the same environment).
# An earlier run of this script appeared to show 100% accuracy for it, but
# that was a measurement artifact: NaN comparisons in Python always return
# False, so sorted()/max() silently default to picking the first dict key
# ("ideal") regardless of actual relevance -- not a real result. Do not
# reuse ms-marco-MiniLM-L-6-v2 results from before this fix.


def run_model(model_name: str, items):
    print(f"\nLoading {model_name} ...")
    # Force CPU -- this torch build's MPS (Apple Silicon GPU) backend crashes
    # on certain linear-layer tensor shapes these cross-encoder models hit.
    few_shot = model_name.endswith("::fewshot")
    base_model_name = model_name[: -len("::fewshot")] if few_shot else model_name
    if base_model_name in QWEN3_RERANKER_MODELS:
        model = Qwen3Reranker(base_model_name, device="cpu", few_shot=few_shot)
    elif model_name in LISTWISE_MODELS:
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True, dtype="float32").to("cpu")
        model.eval()
    else:
        trust = model_name in TRUST_REMOTE_CODE_MODELS
        model = CrossEncoder(model_name, device="cpu", trust_remote_code=trust)

    results = []
    total_time = 0.0
    n_calls = 0

    for item in items:
        candidates = {
            "ideal": item["ideal"],
            "near_miss": item["near_miss"],
            "echo_distractor": item["echo_distractor"],
            **{f"distractor_{i}": d for i, d in enumerate(item["distractors"])},
        }

        t0 = time.time()
        if model_name in LISTWISE_MODELS:
            labels = list(candidates.keys())
            texts = list(candidates.values())
            ranked_out = model.rerank(item["query"], texts)
            # ranked_out is sorted by relevance already; map back to labels via index
            scores_by_index = {r["index"]: r["relevance_score"] for r in ranked_out}
            scores = [scores_by_index[i] for i in range(len(texts))]
        else:
            pairs = [[item["query"], text] for text in candidates.values()]
            scores = model.predict(pairs)
        elapsed = time.time() - t0
        total_time += elapsed
        n_calls += len(candidates)

        if np.isnan(scores).any():
            raise RuntimeError(
                f"{model_name} produced NaN score(s) for item {item['label']!r} -- "
                "a broken model/environment combination will otherwise silently "
                "default to picking the first dict key via max()/sorted(), which "
                "looks like a valid (and misleadingly perfect) result but isn't."
            )

        scored = dict(zip(candidates.keys(), scores))
        ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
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
        })

    return results, total_time, n_calls


def summarize(model_name, results, total_time, n_calls):
    n = len(results)
    correct = sum(1 for r in results if r["correct"])
    fooled_by_echo = sum(1 for r in results if r["fooled_by_echo"])
    avg_ideal_rank = sum(r["ideal_rank"] for r in results) / n
    avg_near_miss_rank = sum(r["near_miss_rank"] for r in results) / n
    avg_echo_rank = sum(r["echo_rank"] for r in results) / n
    avg_latency_per_item = total_time / len(results)

    print(f"\n{'='*70}\n{model_name}\n{'='*70}")
    print(f"  top-1 accuracy (ideal ranked #1):  {correct}/{n} ({100*correct/n:.0f}%)")
    print(f"  fooled by echo_distractor:          {fooled_by_echo}/{n}")
    print(f"  avg ideal rank (1=best, 6=worst):   {avg_ideal_rank:.2f}")
    print(f"  avg near_miss rank:                  {avg_near_miss_rank:.2f}")
    print(f"  avg echo_distractor rank:             {avg_echo_rank:.2f}")
    print(f"  avg latency per item (6 pairs):       {avg_latency_per_item*1000:.0f}ms  ({n_calls} pairs, {total_time:.1f}s total)")

    for r in results:
        status = "OK" if r["correct"] else ("ECHO-FOOLED" if r["fooled_by_echo"] else "MISS")
        print(f"    [{status}] {r['label']}: ideal_rank={r['ideal_rank']} near_miss_rank={r['near_miss_rank']} echo_rank={r['echo_rank']}")


if __name__ == "__main__":
    for model_name in MODELS:
        results, total_time, n_calls = run_model(model_name, BENCHMARK_ITEMS)
        summarize(model_name, results, total_time, n_calls)
