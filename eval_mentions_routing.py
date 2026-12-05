"""
A/B eval: does the mentions/references feature actually improve retrieval
accuracy, overall and specifically for mention-only planted facts?

Runs every planted_fact's query from synthetic_world_state.json through
answer_query() twice -- once with MENTIONS_ENABLED=true, once with it
forced to false -- against the SAME loaded corpus (mentioned_user_ids is
already stored either way; the flag only controls whether routing uses it).
Judges each answer's correctness with a cheap substring/keyword check
against the planted ground-truth answer (not a full LLM judge, since the
ground truth answers here are short factual strings).

Prerequisite: load_synthetic_data.py has been run, and update_conversations/
update_slices have been run until the corpus is fully summarized (mentions
extracted and stored) -- this script only toggles ROUTING, not extraction.
"""

import json
import os
import re
import sys
from pathlib import Path

WORLD_STATE_PATH = Path("synthetic_world_state.json")


def load_facts():
    world_state = json.loads(WORLD_STATE_PATH.read_text())
    return world_state["planted_facts"]


NEGATIVE_ANSWER_PATTERNS = re.compile(
    r"\b(couldn't find|could not find|no (direct )?information|"
    r"no (specific )?mention|not (currently |explicitly )?(mentioned|found|available)|"
    r"doesn't (provide|mention|indicate)|does not (provide|mention|indicate)|"
    r"unable to find|there is no|there's no|i'm sorry but)\b",
    re.IGNORECASE,
)


def keyword_hit(answer_text: str, expected: str) -> bool:
    """
    Cheap correctness check: an answer only counts as correct if it (a) does
    NOT read as an explicit non-answer ("I couldn't find any information...")
    AND (b) contains the majority of the expected answer's salient tokens
    (numbers, capitalized proper nouns). (a) matters because a negative
    answer can still contain the subject's name (e.g. "no information about
    Priya getting engaged") and would otherwise score as a false positive
    purely from name overlap -- this happened in practice and is why the
    check exists.
    """
    if NEGATIVE_ANSWER_PATTERNS.search(answer_text):
        return False

    tokens = re.findall(r"\$?\d+[\w%]*|\b[A-Z][a-zA-Z]+\b", expected)
    tokens = [t for t in tokens if t.lower() not in ("the", "a", "an", "in", "learned", "from")]
    if not tokens:
        return expected.lower() in answer_text.lower()
    answer_lower = answer_text.lower()
    hits = sum(1 for t in tokens if t.lower() in answer_lower)
    return hits >= max(1, len(tokens) // 2)  # majority of salient tokens present


def run_pass(mentions_enabled: bool, facts):
    os.environ["MENTIONS_ENABLED"] = "true" if mentions_enabled else "false"
    for mod in list(sys.modules):
        if mod == "route_query":
            del sys.modules[mod]
    import route_query as rq

    print(f"\n{'='*80}\nMENTIONS_ENABLED={mentions_enabled}\n{'='*80}")

    results = []
    for fact in facts:
        query = fact["query"]
        try:
            answer = rq.answer_query(query, time_hint="")
        except Exception as e:
            answer = f"<ERROR: {e!r}>"

        correct = keyword_hit(answer, fact["answer"])
        results.append({
            "query": query,
            "expected": fact["answer"],
            "answer": answer,
            "correct": correct,
            "is_mention_only": fact.get("is_mention_only", False),
        })
        tag = "MENTION-ONLY" if fact.get("is_mention_only") else "participant"
        status = "OK" if correct else "MISS"
        print(f"  [{status}] ({tag}) {query!r}")
        print(f"      expected: {fact['answer']}")
        print(f"      got:      {answer[:200]}")

    return results


def summarize(label_on, results_on, label_off, results_off):
    def rate(results, subset=None):
        items = [r for r in results if subset is None or r["is_mention_only"] == subset]
        if not items:
            return None
        return sum(1 for r in items if r["correct"]) / len(items), len(items)

    print(f"\n{'='*80}\nSUMMARY\n{'='*80}")
    for label, results in [(label_on, results_on), (label_off, results_off)]:
        overall = rate(results)
        mention_only = rate(results, subset=True)
        participant = rate(results, subset=False)
        print(f"\n{label}:")
        print(f"  overall:        {overall[0]*100:.0f}% ({overall[1]} facts)" if overall else "  overall: n/a")
        print(f"  mention-only:   {mention_only[0]*100:.0f}% ({mention_only[1]} facts)" if mention_only else "  mention-only: n/a")
        print(f"  participant:    {participant[0]*100:.0f}% ({participant[1]} facts)" if participant else "  participant: n/a")


if __name__ == "__main__":
    facts = load_facts()
    results_on = run_pass(True, facts)
    results_off = run_pass(False, facts)
    summarize("MENTIONS ON", results_on, "MENTIONS OFF", results_off)

    out_path = "/private/tmp/claude-501/s/547459629493/scratchpad/mentions_routing_eval_results.json"
    with open(out_path, "w") as f:
        json.dump({"mentions_on": results_on, "mentions_off": results_off}, f, indent=2)
    print(f"\nFull results saved to {out_path}")
