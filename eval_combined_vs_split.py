"""
Eval: does combining summary+mentions into ONE call (current approach) hurt
accuracy compared to TWO separate calls (one pure summarization, one pure
mention-extraction)?

Checks, per backend, per test case:
  - combined: single call asking for {"summary", "mentions"} JSON
  - split: one plain-prose summarization call, then a second call that only
    extracts mentions (as a JSON list, not mixed with prose)

Compares:
  - mention extraction correctness (exact set match vs. planted ground truth)
  - summary quality is NOT scored numerically here (no ground truth for
    "good summary") but both are printed side by side for manual comparison
  - call count / latency tradeoff is inherent (split = 2x calls) and not
    measured here, just noted
"""

import json
import os
import sys
import time

COMBINED_PROMPT_TEMPLATE = """Summarize the following iMessage conversation in 1-2 sentences.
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

SPLIT_SUMMARY_PROMPT_TEMPLATE = """Summarize the following iMessage conversation in 1-2 sentences.

Conversation:
{text}

Summary:"""

SPLIT_MENTIONS_PROMPT_TEMPLATE = """Read the following iMessage conversation. List any people mentioned
in it who are NOT senders in it (i.e. third parties referred to, not participants).

Conversation:
{text}

Return STRICT JSON ONLY in this exact format:
{{"mentions": ["Name1", "Name2"]}}

Rules:
- Only include people other than the senders shown above.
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


def extract_json(raw):
    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except Exception:
                return None
        return None


def mentions_set(data):
    if not isinstance(data, dict):
        return None
    mentions = data.get("mentions")
    if not isinstance(mentions, list):
        return None
    return {str(m).strip().lower() for m in mentions}


def run_combined(backend_module, case):
    prompt = COMBINED_PROMPT_TEMPLATE.format(text=case["text"])
    t0 = time.time()
    resp = backend_module.generate(prompt, max_output_tokens=150)
    elapsed = time.time() - t0
    raw = resp.output_text.strip()
    data = extract_json(raw)
    mset = mentions_set(data)
    summary = data.get("summary") if isinstance(data, dict) else None
    return {
        "summary": summary,
        "mentions": mset,
        "correct": mset == case["expected_mentions"] if mset is not None else False,
        "json_ok": data is not None,
        "elapsed": elapsed,
        "num_calls": 1,
    }


def run_split(backend_module, case):
    t0 = time.time()
    summary_prompt = SPLIT_SUMMARY_PROMPT_TEMPLATE.format(text=case["text"])
    summary_resp = backend_module.generate(summary_prompt, max_output_tokens=80)
    summary = summary_resp.output_text.strip()

    mentions_prompt = SPLIT_MENTIONS_PROMPT_TEMPLATE.format(text=case["text"])
    mentions_resp = backend_module.generate(mentions_prompt, max_output_tokens=80)
    elapsed = time.time() - t0
    raw = mentions_resp.output_text.strip()
    data = extract_json(raw)
    mset = mentions_set(data)
    return {
        "summary": summary,
        "mentions": mset,
        "correct": mset == case["expected_mentions"] if mset is not None else False,
        "json_ok": data is not None,
        "elapsed": elapsed,
        "num_calls": 2,
    }


def run_for_backend(backend: str):
    os.environ["LLM_BACKEND"] = backend
    for mod in list(sys.modules):
        if mod == "llm_backend":
            del sys.modules[mod]
    import llm_backend

    print(f"\n{'='*80}\nBACKEND: {backend} (model={llm_backend.get_model()})\n{'='*80}")

    combined_results, split_results = [], []

    for case in TEST_CASES:
        c = run_combined(llm_backend, case)
        s = run_split(llm_backend, case)
        combined_results.append(c)
        split_results.append(s)

        print(f"\n[{case['label']}] expected={sorted(case['expected_mentions'])}")
        print(f"  combined: mentions={c['mentions']} correct={c['correct']} "
              f"json_ok={c['json_ok']} time={c['elapsed']:.2f}s")
        print(f"    summary: {c['summary']!r}")
        print(f"  split:    mentions={s['mentions']} correct={s['correct']} "
              f"json_ok={s['json_ok']} time={s['elapsed']:.2f}s")
        print(f"    summary: {s['summary']!r}")

    return combined_results, split_results


def summarize(label, combined_results, split_results):
    n = len(TEST_CASES)
    c_ok = sum(1 for r in combined_results if r["correct"])
    s_ok = sum(1 for r in split_results if r["correct"])
    c_time = sum(r["elapsed"] for r in combined_results)
    s_time = sum(r["elapsed"] for r in split_results)
    print(f"\n{'='*80}\nSUMMARY ({label})\n{'='*80}")
    print(f"Mention accuracy -- combined: {c_ok}/{n}   split: {s_ok}/{n}")
    print(f"Total time       -- combined: {c_time:.2f}s   split: {s_time:.2f}s "
          f"({s_time/c_time:.2f}x)" if c_time else "")
    print(f"Call count       -- combined: {n}x1={n}   split: {n}x2={n*2}")


if __name__ == "__main__":
    for backend in ("openai", "ollama"):
        combined, split = run_for_backend(backend)
        summarize(backend, combined, split)
