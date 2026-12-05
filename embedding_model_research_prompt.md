# Research task: picking a retrieval model/combo for a personal-messaging memory system

## Background

We're building a personal iMessage memory/retrieval system: messages get chunked into
conversations, summarized hierarchically (conversation -> day -> week -> month, plus
per-person summaries), and a query router does a beam search over these summaries using
embedding-based cosine similarity to find relevant evidence before an LLM writes the
final answer.

We want to find the best model or model combo for the **retrieval/ranking step**:
given a user's query and a shortlist of candidate summary texts, rank which candidates
actually answer the query. This is NOT about the generation/answer-writing step (that's
already handled separately by an LLM) -- purely about retrieval ranking.

## What we've already tried, and what we found

We built a 24-item hand-authored benchmark (see `embedding_benchmark_data.py` in this
repo for the exact data). Each item has a short conversational QUERY and 6 candidate
texts styled like our real stored summaries (casual, fragment-friendly prose, not formal
writing):

- `ideal`: the one candidate that actually answers the query
- `near_miss`: same topic/person, but doesn't answer the specific question (low lexical
  overlap with the query -- tests topical confusion)
- `echo_distractor`: a reaction-style line ("wait, X got engaged??") that has HIGH
  lexical/semantic overlap with the query but is strictly less informative than `ideal`
  -- just confirms the premise instead of answering it. This is the realistic
  messaging-app failure mode and the hardest case in the set.
- 3 plain `distractors`: unrelated content, each sharing a token or two with the query

A good model should rank `ideal` #1 for every item. We measure: top-1 accuracy, how
often it gets fooled by picking `echo_distractor` over `ideal`, and average rank of
`ideal`.

**Example item** (full field set, see the data file for all 24):
```python
{
    "label": "priya_fiance",
    "query": "who's priya engaged to",
    "ideal": "Mike mentioned Priya's fiancé is someone she's been dating for almost two years, though he wasn't sure of many details.",
    "near_miss": "Priya mentioned she's been in a relationship for a while but hasn't talked about it much lately.",
    "echo_distractor": "Sarah texted \"WAIT who is Priya even engaged to\" right after hearing the news, clearly caught off guard.",
    "distractors": [
        "Sarah talked about setting up a friend on a blind date next weekend.",
        "Jordan joked about being perpetually single and not minding it.",
        "Alex mentioned he's been using a dating app but hasn't had much luck.",
    ],
}
```

**Results so far** (all tested on this same 24-item set; latency is per-query,
i.e. embedding/scoring 6 candidates against 1 query):

| Approach | Top-1 acc | Fooled by echo | Avg ideal rank | Latency |
|---|---|---|---|---|
| OpenAI text-embedding-3-large (bi-encoder, symmetric, current prod setup) | 19/24 (79%) | 4/24 | 1.29 | ~236ms |
| qwen3-embedding:0.6b via Ollama, plain (no instruction prefix) | 9-18/24 (unstable across runs) | 12/24 | 1.4-1.9 | ~27-104ms |
| qwen3-embedding:0.6b via Ollama, WITH trained query-side instruction prefix ("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ") | 17-19/24 (~75-79%) | 4-6/24 | 1.08-1.4 | ~27ms |
| cross-encoder/ms-marco-TinyBERT-L2-v2 (small, MS-MARCO-trained reranker) | 14/24 (58%) | 10/24 | 1.54 | ~28ms (but scales linearly with candidate count, can't be precomputed) |
| BAAI/bge-reranker-v2-m3 (larger, multilingual reranker) | 19/24 (79%) | 4/24 | 1.29 | ~318ms (same scaling caveat) |

**Key finding so far:** nothing we've tried reliably solves the `echo_distractor` case
(reaction text fooling the ranker via surface overlap) -- every approach tops out
around 75-80% on this 24-item set, and the "best" options are statistically tied, not a
clean win for any one of them. The MS-MARCO-trained cross-encoder was notably *worse*
than everything else, consistent with the hypothesis that it's trained on formal
web-article phrasing and penalizes short casual text -- this is a real concern to keep
testing for, not just a one-off result.

**Caveat on the cross-encoder numbers:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
(a very commonly recommended reranker) produced NaN output in our environment (macOS,
Apple Silicon, a specific torch/transformers version combo) for reasons we didn't fully
root-cause (ruled out: corrupted weights, cache issues, transformers version). Any
researcher re-running this should sanity-check for NaN scores before trusting results --
NaN silently breaks `sorted()`/`max()` in Python (always picks the first item), which
can look like a suspiciously perfect result when it's actually broken.

## What we want tested next

1. **Qwen3-Reranker** (the actual cross-encoder-style reranker from the Qwen3 family,
   distinct from qwen3-embedding which is a bi-encoder) -- not yet tested. Available
   sizes: 0.6B, 4B, 8B. This is the most promising untested candidate given qwen3's
   asymmetric embedding already performed well.
2. **Any other reranker specifically fine-tuned on conversational/chat-style text**
   rather than web-search passages (MS-MARCO-family models are trained on Bing query
   logs + formal web passages, which seems to be why they struggle here).
3. **Whether a two-stage pipeline (bi-encoder narrows candidates -> reranker re-scores
   the shortlist) actually beats a bi-encoder alone**, given that so far no reranker
   has beaten the best bi-encoder's accuracy on this benchmark -- only tied it, at
   higher latency. We need a reranker that's an outright win, not just a tie, to
   justify the added architectural complexity and latency (a reranker can't be
   precomputed/stored like an embedding -- it requires N fresh forward passes per
   query, scaling with however many candidates survive the embedding-based narrowing
   step, so its cost only makes sense against a small shortlist, never the full corpus).

## Constraints

- Must be runnable fully locally (we're moving away from OpenAI for cost/privacy
  reasons) OR be clearly justified if not -- i.e., if something closed/API-based wins
  decisively, say so, but local-first is the preference.
- Models in the few-hundred-MB to low-single-digit-GB range preferred (this runs on a
  personal machine, not a server cluster).
- Report accuracy AND latency for anything tested -- a model that's slightly more
  accurate but 10x slower needs to be flagged as a real tradeoff, not just a win.
