"""
Benchmarks strategy A (cosine + answer_query) on the 10 planted facts under
two context-block content modes: "conversation" (raw transcript only, i.e.
the real route_query.query_with_conversations() behavior, unmodified) vs
"conversation+summary" (raw transcript plus the summarizer's resolved-
reference summary_text appended per block). Does NOT modify route_query.py
-- the conv+summary variant is a standalone copy of query_with_conversations
defined here.

Usage: python3 testing/run_content_mode_benchmark_a.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import route_query as rq
from user_profile import USER_PROFILE
from planted_facts import PLANTED_FACTS

LOG_DIR = os.path.join("testing", "logs")


def query_with_conversations_plus_summary(query, routing):
    top_convos = routing.get("top_k_conversations", [])
    if not top_convos:
        return "I couldn't find any relevant conversations."

    target_user = routing.get("target_user")
    context_blocks = []
    for i, convo in enumerate(top_convos, start=1):
        tag = (
            f" [{target_user} was MENTIONED by others here, but did not participate]"
            if convo.get("is_mention_only")
            else ""
        )
        context_blocks.append(
            f"Conversation {i}{tag}:\n{convo['conversation_text']}\n\n"
            f"Summary of Conversation {i} (may include extra context, e.g. who a "
            f"pronoun refers to, that isn't explicit in the raw messages above):\n"
            f"{convo.get('summary_text') or '(no summary available)'}"
        )

    context_text = "\n\n".join(context_blocks)
    full_name = USER_PROFILE["full_name"]
    name = USER_PROFILE.get("preferred_name", full_name)

    system_prompt = (
        "You are an assistant with access to retrieved conversations. "
        "Some conversations are tagged as containing only a MENTION of the "
        "query's target person rather than their direct participation -- treat "
        "such content as secondhand/hearsay and say so explicitly if you rely on it, "
        "rather than presenting it with the same confidence as the person's own words. "
        "Answer the user's question ONLY using the information in the provided conversations. "
        f"If the conversations do not contain the needed information, say so clearly. Note that the person querying is {full_name}, so respond as if you are answering to {name}.\n\n"
        "Conversations:\n" + context_text
    )

    return rq.answer_with_context(query, system_prompt)


def run_variant(query, time_hint, answer_fn):
    t0 = time.monotonic()
    routing = rq.route_query(query=query, top_k=5, beam_width=3, time_hint=time_hint, use_zerank=False)
    answer = answer_fn(query, routing)

    LEVELS = ["day", "week", "month"]
    if routing["time_info"] and routing["time_info"]["unit"] != "none":
        LEVELS = LEVELS[: LEVELS.index(routing["time_info"]["unit"]) + 1]
    for level in LEVELS:
        needs_broader = rq.scope_judge(query, answer, level)
        if not needs_broader:
            break
        answer = rq.query_with_slice_level(query, routing, level)

    return answer, time.monotonic() - t0


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    summary_lines = []

    for i, fact in enumerate(PLANTED_FACTS, start=1):
        query = fact["query"]
        time_hint = fact["time_hint"]
        expected = fact["expected"]
        conv_id = fact["conversation_id"]

        print(f"\n[{i}/{len(PLANTED_FACTS)}] {query!r} (time_hint={time_hint!r}, source conv {conv_id})")

        answer_raw, time_raw = run_variant(query, time_hint, rq.query_with_conversations)
        answer_cs, time_cs = run_variant(query, time_hint, query_with_conversations_plus_summary)

        print(f"  [raw]      ({time_raw:.1f}s): {answer_raw}")
        print(f"  [conv+sum] ({time_cs:.1f}s): {answer_cs}")

        summary_lines.append(
            f"[{i:02d}] query: {query!r}  (conv {conv_id}, time_hint={time_hint!r})\n"
            f"     expected:  {expected}\n"
            f"     [raw]      ({time_raw:.1f}s): {answer_raw}\n"
            f"     [conv+sum] ({time_cs:.1f}s): {answer_cs}\n"
        )

    summary_path = os.path.join(LOG_DIR, "content_mode_summary_a.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))

    print(f"\nAll done. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
