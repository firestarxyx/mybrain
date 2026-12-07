"""
Tests two answer-synthesis strategies meant to work around a failure mode
found in eval_context_presentation.py: llama3.1:8b (the default Ollama
generation model) sometimes fails to pick out the correct candidate even
when it's ranked #1 by zerank-1-small with a real, clear score margin --
it gets distracted by a near_miss or echo_distractor sitting alongside it
and reasons about the wrong one, or claims no information exists at all.
The hypothesis: this is a multi-document comparison weakness, not a
ranking or single-document reading problem, so breaking the task into
single-document steps should help.

Strategies compared, all built on the same zerank-reranked candidate order
(scores not shown, per the finding that showing the number hurts):

  1. baseline: current fixed production behavior -- all candidates in one
     prompt, zerank-reranked order, no score shown. (= zerank_reranked_no_score
     from eval_context_presentation.py, re-measured here for a fair comparison.)

  2. top_only: submit ONLY the #1 zerank-ranked candidate, ask Ollama to
     answer directly (no "good enough" gate -- isolates whether the mere
     ABSENCE of competing candidates fixes the distraction problem).

  3. per_candidate_then_pick: ask Ollama to answer using EACH candidate in
     isolation (one call per candidate, so it never has to compare), then
     a final arbitration call that sees only the per-candidate answers
     (not the raw transcripts) and picks the most informative one.

Candidates and zerank scores are fetched once per query and shared across
all 3 strategies for a fair, fixed-retrieval comparison.
"""

import json
from route_query import route_query, answer_with_context
from llm_backend import generate as llm_generate
from user_profile import USER_PROFILE
from embedding_benchmark_data import BENCHMARK_ITEMS
from eval_context_presentation import (
    load_mention_only_facts,
    load_zerank_win_items,
    candidates_from_benchmark_item,
    zerank_scores,
    keyword_hit,
)


def parse_found_answer_json(raw: str):
    """
    Parses `{"found_answer": true/false, "answer": "..."}` from raw LLM
    output, tolerating a conversational prefix/suffix around the JSON
    object the same way mention_extraction.parse_summary_and_mentions does
    -- Ollama has shown it sometimes wraps valid JSON in filler text
    ("Here is the answer in JSON format:\n\n{...}") despite instructions
    not to. Returns (found_answer: bool, answer: str) -- on any parse
    failure, falls back to (False, raw) so a broken JSON response doesn't
    get silently treated as a confident "no" with no visibility into why.
    """
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except Exception:
                data = None

    if not isinstance(data, dict):
        return False, raw

    found_answer = data.get("found_answer")
    if not isinstance(found_answer, bool):
        found_answer = False
    answer = data.get("answer")
    if not isinstance(answer, str):
        answer = raw

    return found_answer, answer

CONFIDENCE_JSON_INSTRUCTION = (
    "\n\nRespond with STRICT JSON ONLY, no other text before or after, in this "
    "exact format: {\"confidence\": \"yes\" or \"maybe\" or \"no\", \"answer\": \"...\"}. "
    "Use \"yes\" only if the conversation directly and explicitly states the "
    "information needed to answer the question. Use \"maybe\" if the "
    "conversation only implies, hints at, or is merely topically related to "
    "the answer without actually stating it outright (e.g. a nickname or "
    "joke that suggests a fact without confirming its specifics). Use \"no\" "
    "if the conversation contains nothing relevant. "
    "The \"answer\" field should be a SELF-CONTAINED statement that names "
    "ALL the critical entities involved (who, what, where, when -- whatever "
    "is relevant) rather than a bare phrase that only makes sense as a "
    "reply to the question -- it will be read later without the original "
    "question for context. For example, write \"Mike was offered a backend "
    "engineering role at Flux\", not just \"a backend engineering role at "
    "Flux\". If confidence is \"no\", \"answer\" should briefly note that "
    "no information was found."
)


def parse_confidence_json(raw: str):
    """
    Parses `{"confidence": "yes"/"maybe"/"no", "answer": "..."}` from raw
    LLM output, same prefix-recovery tolerance as parse_found_answer_json.
    Returns (confidence: str, answer: str) -- on any parse failure, falls
    back to ("no", raw).
    """
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except Exception:
                data = None

    if not isinstance(data, dict):
        return "no", raw

    confidence = data.get("confidence")
    if confidence not in ("yes", "maybe", "no"):
        confidence = "no"
    answer = data.get("answer")
    if not isinstance(answer, str):
        answer = raw

    return confidence, answer


def answer_with_context_confidence(query, context_text):
    """
    Same as answer_with_context_json, but asks for a three-way
    {"confidence": "yes"/"maybe"/"no", "answer": str} instead of a binary
    found_answer, so a caller can distinguish a candidate that directly
    states the answer from one that merely hints at it -- see
    CONFIDENCE_JSON_INSTRUCTION. Returns (confidence, answer_text, raw).
    """
    raw = _call_json(query, context_text, CONFIDENCE_JSON_INSTRUCTION)
    confidence, answer_text = parse_confidence_json(raw)
    return confidence, answer_text, raw


FULL_NAME = USER_PROFILE["full_name"]
PREFERRED_NAME = USER_PROFILE.get("preferred_name", FULL_NAME)


def get_candidates(query):
    routing = route_query(query=query, top_k=5, beam_width=3, time_hint="")
    return routing["target_user"], routing["top_k_conversations"]


def rerank(convos, scores):
    order = sorted(range(len(convos)), key=lambda i: scores[i], reverse=True)
    return [convos[i] for i in order]


def mention_tag(target_user, convo):
    return (
        f" [{target_user} was MENTIONED by others here, but did not participate]"
        if convo.get("is_mention_only")
        else ""
    )


def candidate_body(target_user, convo, content_mode: str):
    """
    content_mode: "conversation" (raw transcript only, current behavior),
    "summary" (summary_text only), or "conversation+summary" (both, with
    the summary explicitly labeled as providing extra resolved context --
    e.g. speaker attribution / cross-reference resolution already worked
    out by the summarizer, per build_summary_prompt's own instructions to
    "resolve pronouns carefully" and "restore missing references" using
    prior context the raw transcript alone doesn't carry forward).
    """
    tag = mention_tag(target_user, convo)
    if content_mode == "conversation":
        return f"Conversation 1{tag}:\n{convo['conversation_text']}"
    if content_mode == "summary":
        return f"Conversation 1 summary{tag}:\n{convo.get('summary_text') or '(no summary available)'}"
    if content_mode == "conversation+summary":
        return (
            f"Conversation 1{tag}:\n{convo['conversation_text']}\n\n"
            f"Summary of Conversation 1 (may include extra context, e.g. who a "
            f"pronoun refers to, that isn't explicit in the raw messages above):\n"
            f"{convo.get('summary_text') or '(no summary available)'}"
        )
    raise ValueError(content_mode)


SYSTEM_PREAMBLE = (
    "You are an assistant with access to retrieved conversations. "
    "Some conversations are tagged as containing only a MENTION of the "
    "query's target person rather than their direct participation -- treat "
    "such content as secondhand/hearsay and say so explicitly if you rely on it, "
    "rather than presenting it with the same confidence as the person's own words. "
    "Answer the user's question ONLY using the information in the provided conversation(s). "
    f"If the conversation(s) do not contain the needed information, say so clearly. "
    f"Note that the person querying is {FULL_NAME}, so respond as if you are answering to {PREFERRED_NAME}."
)

FOUND_ANSWER_JSON_INSTRUCTION = (
    "\n\nRespond with STRICT JSON ONLY, no other text before or after, in this "
    "exact format: {\"found_answer\": true or false, \"answer\": \"...\"}. "
    "found_answer should be true only if the conversation actually contains "
    "information that answers the question -- false if it does not contain "
    "the needed information, even if the conversation is topically related. "
    "The \"answer\" field should be a SELF-CONTAINED statement that names "
    "ALL the critical entities involved (who, what, where, when -- whatever "
    "is relevant) rather than a bare phrase that only makes sense as a "
    "reply to the question -- it will be read later without the original "
    "question for context. For example, write \"Mike was offered a backend "
    "engineering role at Flux\", not just \"a backend engineering role at "
    "Flux\". If found_answer is false, \"answer\" should briefly note that "
    "no information was found."
)


def _call_json(query, context_text, instruction):
    completion = llm_generate(
        input=[
            {"role": "system", "content": context_text + instruction},
            {"role": "user", "content": query},
        ],
        max_output_tokens=400,
        temperature=0,
    )
    return completion.output_text


def answer_with_context_json(query, context_text):
    """
    Same as answer_with_context, but asks for structured JSON output
    ({"found_answer": bool, "answer": str}) instead of free text, so a
    caller can check found_answer directly instead of regex-guessing at
    non-answer phrases in prose. Returns (found_answer, answer_text, raw).
    """
    raw = _call_json(query, context_text, FOUND_ANSWER_JSON_INSTRUCTION)
    found_answer, answer_text = parse_found_answer_json(raw)
    return found_answer, answer_text, raw


def parse_sufficient_json(raw: str):
    """
    Parses `{"sufficient": true/false, "answer": "..."}` from raw LLM
    output, same prefix-recovery tolerance as parse_found_answer_json.
    """
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except Exception:
                data = None

    if not isinstance(data, dict):
        return False, raw

    sufficient = data.get("sufficient")
    if not isinstance(sufficient, bool):
        sufficient = False
    answer = data.get("answer")
    if not isinstance(answer, str):
        answer = raw

    return sufficient, answer


def arbitrate_json(query, context_text):
    raw = _call_json(query, context_text, ARBITRATION_JSON_INSTRUCTION)
    sufficient, answer_text = parse_sufficient_json(raw)
    return sufficient, answer_text, raw


def strategy_baseline(query, target_user, ranked_convos):
    blocks = [
        f"Conversation {i}{mention_tag(target_user, c)}:\n{c['conversation_text']}"
        for i, c in enumerate(ranked_convos, start=1)
    ]
    prompt = SYSTEM_PREAMBLE + "\n\nConversations:\n" + "\n\n".join(blocks)
    return answer_with_context(query, prompt)


def strategy_top_only(query, target_user, ranked_convos):
    top = ranked_convos[0]
    prompt = (
        SYSTEM_PREAMBLE + "\n\nConversation:\n"
        f"Conversation 1{mention_tag(target_user, top)}:\n{top['conversation_text']}"
    )
    return answer_with_context(query, prompt)


def per_candidate_json_calls(query, target_user, ranked_convos):
    """
    Calls answer_with_context_json once per candidate, exactly like
    strategy_per_candidate_then_pick's per-candidate loop, but returns the
    raw (found_answer, answer_text) pairs instead of feeding them into an
    arbitration call -- this is for verifying found_answer agrees with
    keyword_hit() BEFORE trusting it to drive any real logic.
    """
    results = []
    for c in ranked_convos:
        prompt = (
            SYSTEM_PREAMBLE + "\n\nConversation:\n"
            f"Conversation 1{mention_tag(target_user, c)}:\n{c['conversation_text']}"
        )
        found_answer, answer_text, raw = answer_with_context_json(query, prompt)
        results.append({"found_answer": found_answer, "answer": answer_text, "raw": raw})
    return results


ARBITRATION_JSON_INSTRUCTION = (
    "\n\nRespond with STRICT JSON ONLY, no other text before or after, in "
    "this exact format: {\"sufficient\": true or false, \"answer\": \"...\"}. "
    "sufficient should be false if NONE of the candidate answers actually "
    "address the question -- do not force a pick just because something was "
    "provided; a topically-related but non-responsive answer (e.g. mentions "
    "the right person but not the actual thing asked about) still counts as "
    "insufficient. If sufficient is false, \"answer\" should briefly explain "
    "that no real answer was found among the candidates."
)


VERDICT_EXTRACTION_INSTRUCTION = (
    "\n\nBased ONLY on the reasoning above, respond with STRICT JSON ONLY, "
    "no other text before or after, in this exact format: "
    "{\"sufficient\": true or false}. true if the reasoning concluded a "
    "real answer to the question was found among the candidates, false if "
    "it concluded none of them actually answer the question. Note that for "
    "open-ended questions (e.g. 'does X need help with anything'), a single "
    "specific, relevant fact counts as sufficient -- true in that case, even "
    "if it's not an exhaustive list of everything the open-ended wording "
    "could technically cover. Also, judge based on MEANING, not exact "
    "wording -- a reasoning that uses a synonym or paraphrase of a word in "
    "the question (e.g. 'considering' vs 'planning', 'thinking about' vs "
    "'deciding') still counts as answering the question if the meaning "
    "matches."
)


def extract_sufficiency_verdict(query, reasoning_text: str) -> bool:
    """
    Forcing a judgment call directly into JSON in one shot measurably
    degrades llama3.1:8b's judgment quality here -- tested directly: the
    same question/candidate, asked as free text, correctly said the
    candidate "a backend engineering role at Flux" answers "what role did
    mike get offered"; the identical judgment asked via a one-shot
    {"sufficient": true/false} JSON call said false, with templated
    boilerplate ("no real answer was found") instead of real reasoning --
    looked like schema-anchoring, not reasoning about the actual content.
    Splitting into free-text reasoning FIRST, then a separate trivial
    extraction call that just reads off the verdict already reached,
    avoids this: the hard judgment happens in free text, the JSON call
    only has to transcribe a conclusion that's already been made.
    """
    raw = _call_json(query, reasoning_text, VERDICT_EXTRACTION_INSTRUCTION)
    try:
        data = json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        data = None
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except Exception:
                data = None
    if not isinstance(data, dict) or not isinstance(data.get("sufficient"), bool):
        return True  # fail open: don't let a broken extraction call discard a real answer
    return data["sufficient"]


def strategy_per_candidate_then_pick(query, target_user, ranked_convos):
    """
    Per-candidate step uses the structured found_answer JSON call and only
    passes candidates where found_answer=True into arbitration -- per
    eval_found_answer_signal.py, this signal agreed with keyword_hit() on
    37/40 trials, with zero false negatives (it never said "no" when there
    actually was a real answer), so filtering on it is a reasonable
    narrowing step rather than a replacement for judgment.

    The arbitration step reasons in free text (like the original working
    answer_with_context), THEN a separate extract_sufficiency_verdict call
    reads off whether that reasoning concluded a real answer was found --
    seeing eval_answer_strategies.py's module docstring/extract_sufficiency_verdict
    docstring for why this two-step split, not a single JSON call, is used.
    """
    found_candidates = []
    for c in ranked_convos:
        prompt = (
            SYSTEM_PREAMBLE + "\n\nConversation:\n"
            f"Conversation 1{mention_tag(target_user, c)}:\n{c['conversation_text']}"
        )
        found_answer, answer_text, _ = answer_with_context_json(query, prompt)
        if found_answer:
            found_candidates.append(answer_text)

    if not found_candidates:
        return "I couldn't find any information that answers this question.", []

    # NOTE: deliberately NOT labeling these as "Answer N (from a single
    # candidate conversation)" -- tested directly and found that framing
    # makes llama3.1:8b treat the content with excess, spurious skepticism
    # (e.g. rejecting "a backend engineering role at Flux" as not actually
    # answering "what role did Mike get offered" because it "doesn't
    # specify this is Mike's role" -- even though the query itself already
    # establishes that). Presenting the same text as plain candidate notes
    # produced the correct judgment instead.
    if len(found_candidates) == 1:
        notes = found_candidates[0]
    else:
        notes = "\n\n".join(f"- {a}" for a in found_candidates)
    arbitration_prompt = (
        "You have gathered the following note(s) while looking into the "
        "user's question, each from a different source:\n\n"
        + notes +
        "\n\nFirst, briefly reason about whether the notes actually answer "
        "the specific question asked (not just relate to the general "
        "topic), then state your conclusion: either the most informative, "
        "specific answer supported by the notes, written naturally as if "
        f"responding directly to {PREFERRED_NAME}, or that none of the "
        "notes actually answer the question if that's the case. A SHORT "
        "answer can still be completely correct and sufficient -- do not "
        "reject one just for being brief. Note that some questions are "
        "phrased in an open-ended way (e.g. 'does X need help with anything', "
        "'what's going on with X') -- for these, a single specific, relevant "
        "fact IS a complete and sufficient answer. Do not demand an exhaustive "
        "list of every possible thing the open-ended wording could cover, and "
        "do not treat a specific answer as incomplete just because the "
        "question could technically have more than one part to it."
    )
    reasoning_and_answer = answer_with_context(query, arbitration_prompt)
    sufficient = extract_sufficiency_verdict(query, reasoning_and_answer)
    if not sufficient:
        return "I couldn't find any information that answers this question.", found_candidates
    return reasoning_and_answer, found_candidates


STRATEGIES = ["baseline", "top_only", "per_candidate_then_pick"]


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

    tallies = {name: {"correct": 0, "total": 0} for name in STRATEGIES}
    detail = {name: [] for name in STRATEGIES}

    for source, query, expected, target_user, convos, zr_sc in cases:
        print(f"\n{'='*80}\n[{source}] QUERY: {query!r}\nEXPECTED: {expected}\n{'='*80}")
        ranked = rerank(convos, zr_sc)

        answer = strategy_baseline(query, target_user, ranked)
        correct = keyword_hit(answer, expected)
        tallies["baseline"]["total"] += 1
        tallies["baseline"]["correct"] += int(correct)
        detail["baseline"].append({"source": source, "query": query, "correct": correct, "answer": answer})
        print(f"  [{'OK' if correct else 'MISS'}] baseline: {answer[:150]}")

        answer = strategy_top_only(query, target_user, ranked)
        correct = keyword_hit(answer, expected)
        tallies["top_only"]["total"] += 1
        tallies["top_only"]["correct"] += int(correct)
        detail["top_only"].append({"source": source, "query": query, "correct": correct, "answer": answer})
        print(f"  [{'OK' if correct else 'MISS'}] top_only: {answer[:150]}")

        final_answer, per_candidate = strategy_per_candidate_then_pick(query, target_user, ranked)
        correct = keyword_hit(final_answer, expected)
        tallies["per_candidate_then_pick"]["total"] += 1
        tallies["per_candidate_then_pick"]["correct"] += int(correct)
        detail["per_candidate_then_pick"].append({
            "source": source, "query": query, "correct": correct,
            "answer": final_answer, "per_candidate_answers": per_candidate,
        })
        print(f"  [{'OK' if correct else 'MISS'}] per_candidate_then_pick: {final_answer[:150]}")

    print(f"\n{'='*80}\nSUMMARY (all sources combined)\n{'='*80}")
    for name in STRATEGIES:
        t = tallies[name]
        pct = 100 * t["correct"] / t["total"] if t["total"] else 0
        print(f"  {name:30s}: {t['correct']}/{t['total']} ({pct:.0f}%)")

    print(f"\n{'='*80}\nSUMMARY (zerank_win items only)\n{'='*80}")
    for name in STRATEGIES:
        items = [d for d in detail[name] if d["source"].startswith("zerank_win_")]
        if not items:
            continue
        correct = sum(1 for d in items if d["correct"])
        print(f"  {name:30s}: {correct}/{len(items)} ({100*correct/len(items):.0f}%)")

    out_path = "/private/tmp/claude-501/s/547459629493/scratchpad/answer_strategies_eval.json"
    with open(out_path, "w") as f:
        json.dump({"tallies": tallies, "detail": detail}, f, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    run()
