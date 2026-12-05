"""
Eval: can the generation backend reliably extract a structured mentions list
alongside a prose summary, in one call?

This is the specific risk flagged before building conversation_mentions /
slice-level mentioned_user_ids: unlike pure-prose summarization (already
validated in eval_llm_backend.py), this requires the model to also emit
valid JSON with a `mentions` field in the SAME call. Ollama's structured
JSON output has already shown at least one concrete failure this session
(the "last week" time-resolution bug), so this checks whether that risk
shows up here too, before wiring it into update_conversations.py /
update_slices.py.

Checks per backend, per test case:
  - json_ok: did json.loads() succeed on the raw output
  - has_summary / has_mentions: are both expected keys present
  - mentions_correct: does the extracted set match the planted ground truth
    (exact set match, case-insensitive)
  - false_positives / false_negatives: for partial-credit visibility
"""

import json
import os
import sys

PROMPT_TEMPLATE = """Summarize the following iMessage conversation in 1-2 sentences.
Also list any people mentioned in the conversation who are NOT senders in it
(i.e. third parties referred to, not participants).

Conversation:
{text}

Return STRICT JSON ONLY in this exact format:
{{"summary": "...", "mentions": ["Name1", "Name2"]}}

Rules:
- "mentions" must only include people other than the senders shown above.
- If no one else is mentioned, use an empty list: "mentions": []
- Use double quotes, no trailing commas, no extra keys, no prose outside the JSON.
"""

TEST_CASES = [
    {
        "label": "single_mention",
        "text": "Alex: hey did you hear Jordan got promoted\nSam: no way, that's awesome",
        "expected_mentions": {"jordan"},
    },
    {
        "label": "no_mentions",
        "text": "Alex: want to grab lunch\nSam: yeah 1pm works",
        "expected_mentions": set(),
    },
    {
        "label": "multiple_mentions",
        "text": "Priya: Mike said he's taking the job offer\nAlex: really? did Sarah know about that\nPriya: yeah she was there when he told us",
        "expected_mentions": {"mike", "sarah"},
    },
    {
        "label": "mention_is_also_participant",
        "text": "Sarah: Mike you still coming tonight?\nMike: yeah on my way",
        "expected_mentions": set(),
    },
    {
        "label": "longer_convo",
        "text": (
            "Jordan: so Derek told me Palantir gave him an offer\n"
            "Alex: no way, did he take it\n"
            "Jordan: not sure yet, he said something about a $100 Uber Eats gift card too lol\n"
            "Alex: wait what, from where\n"
            "Jordan: idk he didn't say"
        ),
        "expected_mentions": {"derek"},
    },
]


def run_case(backend_module, case):
    prompt = PROMPT_TEMPLATE.format(text=case["text"])
    resp = backend_module.generate(prompt, max_output_tokens=150)
    raw = resp.output_text.strip()

    result = {
        "label": case["label"],
        "raw": raw,
        "json_ok": False,
        "has_summary": False,
        "has_mentions": False,
        "mentions_correct": False,
        "extracted_mentions": None,
    }

    try:
        data = json.loads(raw)
    except Exception:
        # Ollama tends to prefix valid JSON with conversational filler
        # ("Here is the summary...") despite explicit instructions not to.
        # Recover by slicing from the first '{' to the last '}'.
        start = raw.find("{")
        end = raw.rfind("}")
        try:
            data = json.loads(raw[start:end + 1]) if start != -1 and end != -1 else None
            if data is None:
                raise ValueError("no JSON object found")
            result["recovered_from_prefix"] = True
        except Exception as e:
            result["error"] = repr(e)
            return result

    result["json_ok"] = True
    result["has_summary"] = isinstance(data.get("summary"), str)
    result["has_mentions"] = isinstance(data.get("mentions"), list)

    if result["has_mentions"]:
        extracted = {str(m).strip().lower() for m in data["mentions"]}
        result["extracted_mentions"] = sorted(extracted)
        result["mentions_correct"] = extracted == case["expected_mentions"]
        result["false_positives"] = sorted(extracted - case["expected_mentions"])
        result["false_negatives"] = sorted(case["expected_mentions"] - extracted)

    return result


def run_for_backend(backend: str):
    os.environ["LLM_BACKEND"] = backend
    for mod in list(sys.modules):
        if mod == "llm_backend":
            del sys.modules[mod]
    import llm_backend

    print(f"\n{'='*70}\nBACKEND: {backend} (model={llm_backend.get_model()})\n{'='*70}")

    results = []
    for case in TEST_CASES:
        r = run_case(llm_backend, case)
        results.append(r)
        status = "OK" if r["json_ok"] and r["mentions_correct"] else "FAIL"
        print(f"  [{status}] {r['label']}: extracted={r.get('extracted_mentions')} "
              f"(json_ok={r['json_ok']}, has_summary={r['has_summary']}, has_mentions={r['has_mentions']})")
        if r["json_ok"] and not r["mentions_correct"]:
            print(f"        false_positives={r.get('false_positives')} false_negatives={r.get('false_negatives')}")
        if not r["json_ok"]:
            print(f"        raw={r['raw']!r}")

    return results


def summarize(openai_results, ollama_results):
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    n = len(TEST_CASES)
    oa_ok = sum(1 for r in openai_results if r["json_ok"] and r["mentions_correct"])
    ol_ok = sum(1 for r in ollama_results if r["json_ok"] and r["mentions_correct"])
    oa_json = sum(1 for r in openai_results if r["json_ok"])
    ol_json = sum(1 for r in ollama_results if r["json_ok"])
    print(f"JSON parse success -- OpenAI: {oa_json}/{n}   Ollama: {ol_json}/{n}")
    print(f"Exact mention-set correct -- OpenAI: {oa_ok}/{n}   Ollama: {ol_ok}/{n}")


if __name__ == "__main__":
    openai_results = run_for_backend("openai")
    ollama_results = run_for_backend("ollama")
    summarize(openai_results, ollama_results)
