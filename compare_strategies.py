"""
Ad-hoc side-by-side comparison of the two retrieval/answer strategies found
in the synthetic-corpus 2x2 eval:

  A) plain cosine retrieval + answer_query()        (won the synth eval, 14/15)
  B) zerank-reranked retrieval + combined strategy   (12/15 and 13/15 on synth,
     respectively, for the other two cells -- B is the "smarter" combo, kept
     here for comparison against real data, not because it won)

Run against your real message history (not the synthetic corpus) to see
whether the synth eval's conclusion (plain cosine wins) still holds once
retrieval runs over real, messier conversations.

Usage:
    python3 compare_strategies.py "Did Mike get a pet recently?"
    python3 compare_strategies.py --file queries.txt

Does not write anything to the DB -- read-only queries.
"""
import argparse
import sys
import time

import route_query as rq
from eval_answer_strategies import (
    answer_with_context_json,
    answer_with_context,
    extract_sufficiency_verdict,
    mention_tag,
    SYSTEM_PREAMBLE,
)


def combined_strategy(query, routing):
    target_user = routing["target_user"]
    ranked_convos = routing["top_k_conversations"]

    found_candidates = []
    for c in ranked_convos:
        prompt = (
            SYSTEM_PREAMBLE + "\n\nConversation:\n"
            f"Conversation 1{mention_tag(target_user, c)}:\n{c['conversation_text']}"
        )
        found_answer, answer_text, _ = answer_with_context_json(query, prompt)
        if found_answer:
            found_candidates.append(answer_text)

    def arbitrate(notes):
        if not notes:
            return None
        notes_text = notes[0] if len(notes) == 1 else "\n\n".join(f"- {n}" for n in notes)
        arbitration_prompt = (
            SYSTEM_PREAMBLE + "\n\n"
            "You have gathered the following note(s) while looking into the "
            "user's question, each from a different source:\n\n"
            + notes_text +
            "\n\nFirst, briefly reason about which note, if any, most directly "
            "and specifically answers the question asked (not just relates to "
            "the general topic) -- prefer concrete, directly responsive facts "
            "(e.g. specific dates, named events) over a note that merely "
            "sounds more detailed or formal in phrasing but is only loosely "
            "related to what was actually asked. Then, on its own final line, "
            "write exactly \"FINAL ANSWER: \" followed by a single, direct, "
            "natural response to the user based on ONLY that one best note -- "
            "do not present multiple candidate notes or hedge between them "
            "on that final line. If none of the notes actually answer the "
            "question, write \"FINAL ANSWER: \" followed by saying so."
        )
        reasoning_and_answer = answer_with_context(query, arbitration_prompt)
        sufficient = extract_sufficiency_verdict(query, reasoning_and_answer)
        if not sufficient:
            return None
        if "FINAL ANSWER:" in reasoning_and_answer:
            return reasoning_and_answer.rsplit("FINAL ANSWER:", 1)[1].strip()
        return reasoning_and_answer

    answer = arbitrate(found_candidates)
    if answer is not None:
        if not rq.scope_judge(query, answer, "day"):
            return answer

    slice_paths = routing["slice_paths"]
    user_focus = routing["user_focus"]
    target_id = rq.contact_to_id(target_user) if target_user else None
    query_vec = rq.embed_query(query)

    notes = list(found_candidates)
    for lvl in ["day", "week", "month"]:
        slice_ids = slice_paths.get(f"{lvl}_ids", [])
        if slice_ids:
            blocks = rq.fetch_and_score_summaries(
                slice_ids=slice_ids, query_vec=query_vec,
                user_focus=user_focus, target_id=target_id,
            )
            for b in blocks:
                if b["text"]:
                    notes.append(f"{lvl.upper()} SUMMARY:\n{b['text']}")

        answer = arbitrate(notes)
        if answer is not None and not rq.scope_judge(query, answer, lvl):
            return answer

    return answer if answer is not None else "I couldn't find any information that answers this question."


def compare(query: str):
    print(f"\n{'='*80}\nQUERY: {query!r}\n{'='*80}")

    t0 = time.monotonic()
    answer_a = rq.answer_query(query, time_hint="", top_k=5, beam_width=3, use_zerank=False)
    time_a = time.monotonic() - t0
    print(f"\n[A] cosine + answer_query ({time_a:.2f}s):")
    print(answer_a)

    t0 = time.monotonic()
    routing = rq.route_query(query=query, top_k=5, beam_width=3, use_zerank=True)
    answer_b = combined_strategy(query, routing)
    time_b = time.monotonic() - t0
    print(f"\n[B] zerank + combined ({time_b:.2f}s):")
    print(answer_b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="A single query to compare")
    parser.add_argument("--file", help="Path to a file with one query per line")
    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            queries = [line.strip() for line in f if line.strip()]
    elif args.query:
        queries = [args.query]
    else:
        print("Provide a query string or --file path.")
        sys.exit(1)

    for q in queries:
        compare(q)


if __name__ == "__main__":
    main()
