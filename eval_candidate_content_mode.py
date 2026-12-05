"""
Isolated test: does including summary_text (alone, or alongside the raw
conversation) improve the per-candidate answer-extraction step, compared
to raw conversation text alone (current behavior)?

Motivation: conversation summaries are generated with explicit instructions
(build_summary_prompt in update_conversations.py) to "resolve pronouns
carefully" and "restore missing references" using context the raw
transcript alone doesn't carry -- so a summary might disambiguate exactly
the kind of confusion we found in production (conv 351's raw dialogue
mentions "ur sister's engagement" in a way that, read in isolation, can
get confused with a DIFFERENT conversation's "Priya got engaged").

Only run on the 5 synthetic mention-only queries (real DB conversations
with real stored summaries) -- the 3 zerank_win benchmark items have no
underlying raw conversation, so summary-only and conversation+summary
would be identical there and add nothing to this specific comparison.

Compares 3 content modes for the SAME per-candidate extraction step
(answer_with_context_json), holding everything else fixed:
  - conversation: raw transcript only (current production behavior)
  - summary: summary_text only
  - conversation+summary: both, with the summary labeled as extra context
"""

import json
from eval_answer_strategies import (
    get_candidates, rerank, candidate_body, SYSTEM_PREAMBLE,
    answer_with_context_json,
)
from eval_context_presentation import load_mention_only_facts, zerank_scores, keyword_hit

CONTENT_MODES = ["conversation", "summary", "conversation+summary"]


def run():
    tallies = {mode: {"correct": 0, "total": 0} for mode in CONTENT_MODES}
    detail = {mode: [] for mode in CONTENT_MODES}

    for fact in load_mention_only_facts():
        query, expected = fact["query"], fact["answer"]
        target_user, convos = get_candidates(query)
        if not convos:
            print(f"(no candidates retrieved for {query!r}, skipping)")
            continue

        zr_sc = zerank_scores(query, convos)
        ranked = rerank(convos, zr_sc)

        print(f"\n{'='*80}\nQUERY: {query!r}\nEXPECTED: {expected}\n{'='*80}")

        for mode in CONTENT_MODES:
            # Only check the TOP zerank-ranked candidate -- this isolates
            # the extraction-quality question without re-introducing the
            # multi-candidate arbitration variable we're not testing here.
            top = ranked[0]
            body = candidate_body(target_user, top, mode)
            prompt = SYSTEM_PREAMBLE + "\n\nConversation:\n" + body
            found_answer, answer_text, raw = answer_with_context_json(query, prompt)
            correct = found_answer and keyword_hit(answer_text, expected)

            tallies[mode]["total"] += 1
            tallies[mode]["correct"] += int(correct)
            detail[mode].append({
                "query": query, "correct": correct,
                "found_answer": found_answer, "answer": answer_text,
            })
            print(f"  [{'OK' if correct else 'MISS'}] {mode:22s} found_answer={found_answer!s:5s} {answer_text[:120]}")

    print(f"\n{'='*80}\nSUMMARY\n{'='*80}")
    for mode in CONTENT_MODES:
        t = tallies[mode]
        pct = 100 * t["correct"] / t["total"] if t["total"] else 0
        print(f"  {mode:22s}: {t['correct']}/{t['total']} ({pct:.0f}%)")

    out_path = "/private/tmp/claude-501/s/547459629493/scratchpad/candidate_content_mode_eval.json"
    with open(out_path, "w") as f:
        json.dump({"tallies": tallies, "detail": detail}, f, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    run()
