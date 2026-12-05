"""
A/B/C/D/E/F eval: for the final answer-synthesis LLM call, does how
retrieved conversations are PRESENTED in the prompt (score shown or not,
score-sorted order or shuffled) affect answer correctness -- independent
of whether retrieval itself found the right conversation?

Motivated by a real failure case: for "Did Priya get engaged? What
happened?", the correct conversation (Mike telling Aniketh "Priya got
engaged over the weekend") was retrieved as a candidate, but ranked LAST
(score=0.46) behind an unrelated conversation that also contains the word
"engagement" but about a different person (score=0.59, "ur sister's
engagement"). The LLM picked the wrong one. Two confounded variables:
  1. ORDER: conversations are listed score-sorted, so the wrong answer
     appears first -- a known position/recency bias in long-context prompts.
  2. SCORE DISPLAY: the literal "(score=0.5935)" text may look like an
     explicit confidence signal to the LLM ("highest score = most relevant"),
     even though we know from eval_embedding_benchmark.py / eval_cross_encoder.py
     that raw cosine deltas at this scale are not a reliable relevance signal.

This script isolates those two variables (2x2: order shown/shuffled x
score shown/hidden -- "both" and "neither" are the diagonal, "order only"
and "score only" are the off-diagonal), then repeats the 2 informative
off-diagonal + both-combos using zerank-1-small relevance scores instead
of OpenAI cosine scores, since zerank scored 0/24 on the exact same kind
of lexical-collision failure in the cross-encoder benchmark.

Candidates are fixed to the real retrieved set for each query (via
route_query()) so this only varies PRESENTATION, not retrieval itself.
"""

import json
import random
from pathlib import Path

from route_query import route_query, answer_with_context
from user_profile import USER_PROFILE
from embedding_benchmark_data import BENCHMARK_ITEMS

WORLD_STATE_PATH = Path("synthetic_world_state.json")

# These 3 hand-authored benchmark items (from embedding_benchmark_data.py)
# are the exact cases where zerank-1-small beat OpenAI text-embedding-3-large
# on the 24-item discriminability benchmark -- OpenAI got fooled into
# ranking the echo_distractor (a reaction/question repeating the query's
# topic without answering it) above the real answer; zerank ranked the
# real answer first. Included here to see whether that embedding-level win
# actually survives into a real generated answer, under the same
# order/score presentation variants as the synthetic mention-only facts.
ZERANK_WIN_LABELS = {"sarah_couch", "mike_startup_role", "weekend_dinner_place"}


def load_mention_only_facts():
    world_state = json.loads(WORLD_STATE_PATH.read_text())
    return [f for f in world_state["planted_facts"] if f.get("is_mention_only")]


def load_zerank_win_items():
    return [item for item in BENCHMARK_ITEMS if item["label"] in ZERANK_WIN_LABELS]


def get_candidates(query):
    routing = route_query(query=query, top_k=5, beam_width=3, time_hint="")
    return routing["target_user"], routing["top_k_conversations"]


def candidates_from_benchmark_item(item):
    """
    Builds the same {conversation_id, score, conversation_text, is_mention_only}
    shape get_candidates() returns, but from a hand-authored benchmark item's
    fixed 5 candidates (ideal/near_miss/echo_distractor/2 distractors) instead
    of a live DB retrieval -- these items only define 3 distractors, so take
    all of them. None of these are "mention-only" in the synthetic-DB sense,
    so is_mention_only is always False here.
    """
    candidates = {
        "ideal": item["ideal"],
        "near_miss": item["near_miss"],
        "echo_distractor": item["echo_distractor"],
        **{f"distractor_{i}": d for i, d in enumerate(item["distractors"])},
    }
    return None, [
        {"conversation_id": label, "conversation_text": text, "is_mention_only": False}
        for label, text in candidates.items()
    ]


def openai_scores_for(query, convos):
    from eval_embedding_benchmark import embed_openai, cosine
    query_emb, _ = embed_openai(query)
    scores = []
    for c in convos:
        emb, _ = embed_openai(c["conversation_text"])
        scores.append(cosine(query_emb, emb))
    return scores


_ZERANK_MODEL = None


def _get_zerank_model():
    global _ZERANK_MODEL
    if _ZERANK_MODEL is None:
        from sentence_transformers import CrossEncoder
        _ZERANK_MODEL = CrossEncoder("zeroentropy/zerank-1-small", device="cpu", trust_remote_code=True)
    return _ZERANK_MODEL


def zerank_scores(query, convos):
    model = _get_zerank_model()
    pairs = [[query, c["conversation_text"]] for c in convos]
    return model.predict(pairs)


def build_prompt(query, target_user, convos, scores, show_order: bool, show_score: bool, rerank: bool = False):
    """
    convos/scores are the REAL retrieved set/scores. By default "order"
    means the original cosine-sorted order convos already come in --
    show_order controls whether that's preserved (True) or shuffled
    (False, fixed seed). show_score controls whether the literal score
    number is written into each block's label.

    rerank=True means `scores` actually determines presentation order too
    (sorted desc by `scores`, ignoring convos' original order) -- this is
    the real "use a reranker" case, as opposed to the earlier variants
    that only swapped which NUMBER was displayed without changing order.
    """
    if rerank:
        indices = sorted(range(len(convos)), key=lambda i: scores[i], reverse=True)
    else:
        indices = list(range(len(convos)))
        if not show_order:
            random.shuffle(indices)

    context_blocks = []
    for i, idx in enumerate(indices, start=1):
        convo = convos[idx]
        score = scores[idx]
        tag = (
            f" [{target_user} was MENTIONED by others here, but did not participate]"
            if convo.get("is_mention_only")
            else ""
        )
        score_label = f" (score={score:.4f})" if show_score else ""
        context_blocks.append(
            f"Conversation {i}{score_label}{tag}:\n{convo['conversation_text']}"
        )

    context_text = "\n\n".join(context_blocks)
    full_name = USER_PROFILE["full_name"]
    name = USER_PROFILE.get("preferred_name", full_name)

    return (
        "You are an assistant with access to retrieved conversations. "
        "Some conversations are tagged as containing only a MENTION of the "
        "query's target person rather than their direct participation -- treat "
        "such content as secondhand/hearsay and say so explicitly if you rely on it, "
        "rather than presenting it with the same confidence as the person's own words. "
        "Answer the user's question ONLY using the information in the provided conversations. "
        f"If the conversations do not contain the needed information, say so clearly. Note that the person querying is {full_name}, so respond as if you are answering to {name}.\n\n"
        "Conversations:\n" + context_text
    )


def keyword_hit(answer_text, expected):
    import re
    negative_patterns = re.compile(
        r"\b(couldn't find|could not find|no (direct )?information|"
        r"no (specific )?mention|not (currently |explicitly )?(mentioned|found|available)|"
        r"doesn't (provide|mention|indicate)|does not (provide|mention|indicate)|"
        r"unable to find|there is no|there's no|i'm sorry but)\b",
        re.IGNORECASE,
    )
    if negative_patterns.search(answer_text):
        return False
    tokens = re.findall(r"\$?\d+[\w%]*|\b[A-Z][a-zA-Z]+\b", expected)
    tokens = [t for t in tokens if t.lower() not in ("the", "a", "an", "in", "learned", "from")]
    if not tokens:
        return expected.lower() in answer_text.lower()
    answer_lower = answer_text.lower()
    hits = sum(1 for t in tokens if t.lower() in answer_lower)
    return hits >= max(1, len(tokens) // 2)


VARIANTS = [
    # (name, score_source, show_order, show_score, rerank)
    ("openai_order+score", "openai", True, True, False),
    ("openai_order_only", "openai", True, False, False),
    ("openai_score_only", "openai", False, True, False),
    ("openai_neither", "openai", False, False, False),
    ("zerank_order+score", "zerank", True, True, False),
    ("zerank_order_only", "zerank", True, False, False),
    ("zerank_score_only", "zerank", False, True, False),
    ("zerank_neither", "zerank", False, False, False),
    # Real reranking: zerank's scores determine presentation ORDER too,
    # not just which number is displayed.
    ("zerank_reranked+score", "zerank", True, True, True),
    ("zerank_reranked_no_score", "zerank", True, False, True),
]


def run():
    # Each query source yields (query, expected, target_user, convos, openai_scores, zr_scores).
    cases = []

    for fact in load_mention_only_facts():
        query, expected = fact["query"], fact["answer"]
        target_user, convos = get_candidates(query)
        if not convos:
            print(f"(no candidates retrieved for {query!r}, skipping)")
            continue
        openai_sc = [c["score"] for c in convos]
        zr_sc = zerank_scores(query, convos)
        cases.append(("synthetic_mention_only", query, expected, target_user, convos, openai_sc, zr_sc))

    for item in load_zerank_win_items():
        query, expected = item["query"], item["ideal"]
        target_user, convos = candidates_from_benchmark_item(item)
        openai_sc = openai_scores_for(query, convos)
        zr_sc = zerank_scores(query, convos)
        cases.append((f"zerank_win_{item['label']}", query, expected, target_user, convos, openai_sc, zr_sc))

    tallies = {name: {"correct": 0, "total": 0} for name, *_ in VARIANTS}
    detail = {name: [] for name, *_ in VARIANTS}

    for source, query, expected, target_user, convos, openai_scores, zr_scores in cases:
        print(f"\n{'='*80}\n[{source}] QUERY: {query!r}\nEXPECTED: {expected}\n{'='*80}")

        for name, score_source, show_order, show_score, rerank in VARIANTS:
            scores = openai_scores if score_source == "openai" else zr_scores
            prompt = build_prompt(query, target_user, convos, scores, show_order, show_score, rerank=rerank)
            answer = answer_with_context(query, prompt)
            correct = keyword_hit(answer, expected)
            tallies[name]["total"] += 1
            tallies[name]["correct"] += int(correct)
            detail[name].append({"source": source, "query": query, "correct": correct, "answer": answer})
            print(f"  [{'OK' if correct else 'MISS'}] {name}: {answer[:150]}")

    print(f"\n{'='*80}\nSUMMARY (all sources combined)\n{'='*80}")
    for name, *_ in VARIANTS:
        t = tallies[name]
        pct = 100 * t["correct"] / t["total"] if t["total"] else 0
        print(f"  {name:25s}: {t['correct']}/{t['total']} ({pct:.0f}%)")

    print(f"\n{'='*80}\nSUMMARY (zerank_win items only)\n{'='*80}")
    for name, *_ in VARIANTS:
        items = [d for d in detail[name] if d["source"].startswith("zerank_win_")]
        if not items:
            continue
        correct = sum(1 for d in items if d["correct"])
        print(f"  {name:25s}: {correct}/{len(items)} ({100*correct/len(items):.0f}%)")

    out_path = "/private/tmp/claude-501/s/547459629493/scratchpad/context_presentation_eval.json"
    with open(out_path, "w") as f:
        json.dump({"tallies": tallies, "detail": detail}, f, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    run()
