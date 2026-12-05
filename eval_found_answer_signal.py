"""
Verifies whether the LLM's own self-reported found_answer JSON flag is a
trustworthy signal BEFORE using it anywhere real (e.g. to gate which
per-candidate answers get passed to an arbitration step).

For each (query, candidate) pair across the same 8 test cases used in
eval_answer_strategies.py, calls answer_with_context_json() once per
candidate and compares found_answer against:
  1. keyword_hit() on the SAME answer text -- do the two signals agree?
  2. Ground truth: is this candidate actually the one that should contain
     the answer (we know this for every case here, since each case's
     "ideal"/correct-fact candidate is identifiable).

This is a signal-quality check, not a strategy comparison -- no
arbitration step, no final pick. Just: does found_answer mean what it
claims to mean, often enough to build logic on top of it?
"""

import json
from eval_answer_strategies import (
    get_candidates,
    rerank,
    mention_tag,
    SYSTEM_PREAMBLE,
    answer_with_context_json,
)
from eval_context_presentation import (
    load_mention_only_facts,
    load_zerank_win_items,
    candidates_from_benchmark_item,
    zerank_scores,
    keyword_hit,
)


def run():
    cases = []

    for fact in load_mention_only_facts():
        query, expected = fact["query"], fact["answer"]
        target_user, convos = get_candidates(query)
        if not convos:
            print(f"(no candidates retrieved for {query!r}, skipping)")
            continue
        zr_sc = zerank_scores(query, convos)
        cases.append(("synthetic_mention_only", query, expected, target_user, convos, zr_sc))

    for item in load_zerank_win_items():
        query, expected = item["query"], item["ideal"]
        target_user, convos = candidates_from_benchmark_item(item)
        zr_sc = zerank_scores(query, convos)
        cases.append((f"zerank_win_{item['label']}", query, expected, target_user, convos, zr_sc))

    agree = 0
    disagree = 0
    disagreements = []

    for source, query, expected, target_user, convos, zr_sc in cases:
        print(f"\n{'='*80}\n[{source}] QUERY: {query!r}\nEXPECTED: {expected}\n{'='*80}")
        ranked = rerank(convos, zr_sc)

        for rank, c in enumerate(ranked, start=1):
            prompt = (
                SYSTEM_PREAMBLE + "\n\nConversation:\n"
                f"Conversation 1{mention_tag(target_user, c)}:\n{c['conversation_text']}"
            )
            found_answer, answer_text, raw = answer_with_context_json(query, prompt)
            kw_hit = keyword_hit(answer_text, expected)

            # The "rank 1" candidate is zerank's top pick -- in the
            # zerank_win cases we know this is literally the "ideal" text;
            # for synthetic cases we don't have a clean per-candidate label,
            # so we only compare found_answer vs keyword_hit() agreement,
            # not ground truth, for those.
            is_known_ideal = (
                source.startswith("zerank_win_") and c["conversation_id"] == "ideal"
            )

            matches = found_answer == kw_hit
            if matches:
                agree += 1
            else:
                disagree += 1
                disagreements.append({
                    "source": source, "query": query, "rank": rank,
                    "candidate_id": c.get("conversation_id"),
                    "found_answer": found_answer, "keyword_hit": kw_hit,
                    "answer": answer_text, "raw": raw,
                })

            flag = "AGREE" if matches else "DISAGREE"
            ideal_marker = " [KNOWN IDEAL]" if is_known_ideal else ""
            print(
                f"  [{flag}]{ideal_marker} rank={rank} candidate={c.get('conversation_id')!s:20s} "
                f"found_answer={found_answer!s:5s} keyword_hit={kw_hit!s:5s}  {answer_text[:100]}"
            )

    total = agree + disagree
    print(f"\n{'='*80}\nSUMMARY\n{'='*80}")
    print(f"  agreement: {agree}/{total} ({100*agree/total:.0f}%)")
    print(f"  disagreement: {disagree}/{total} ({100*disagree/total:.0f}%)")

    if disagreements:
        print(f"\n  Disagreement detail:")
        for d in disagreements:
            print(f"    [{d['source']}] rank={d['rank']} candidate={d['candidate_id']}: "
                  f"found_answer={d['found_answer']} vs keyword_hit={d['keyword_hit']}")
            print(f"      answer: {d['answer'][:200]}")

    out_path = "/private/tmp/claude-501/s/547459629493/scratchpad/found_answer_signal_eval.json"
    with open(out_path, "w") as f:
        json.dump({"agree": agree, "disagree": disagree, "disagreements": disagreements}, f, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    run()
