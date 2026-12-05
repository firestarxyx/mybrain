"""
Side-by-side evaluation: OpenAI vs. Ollama for the generation calls this
pipeline relies on. Runs the SAME inputs through both backends and reports
what actually matters per call type:

  - structured JSON calls (routing, time resolution, scope judging):
    JSON parse success rate -- this is the highest-risk failure mode,
    since downstream code does json.loads() on the raw output with only
    a shallow fallback.
  - summarization calls: length-target adherence (using the same
    adaptive length function already wired into the real pipeline) and
    raw text saved for manual side-by-side quality comparison.

Does not touch embeddings -- those stay on OpenAI regardless of LLM_BACKEND.
"""

import json
import sys
import importlib

TEST_QUERIES = [
    "what did I talk to John about last week",
    "how much money did I spend on the trip",
    "remind me what Sarah said about her new apartment",
    "what have I been doing lately",
    "did anyone mention a conference in Austin",
]

TEST_SUMMARIZATION_INPUTS = [
    ("tiny", "yo\nsup\nnm u"),
    ("short", "Sarah: hey are we still on for dinner tonight\nYou: yeah 7pm works\nSarah: perfect see you then"),
    ("medium", " ".join([
        "John: did you see the game last night",
        "You: yeah that was insane, overtime win",
        "John: I know I couldn't believe the last play",
        "You: we should go to one in person sometime",
        "John: for real, let me check ticket prices",
        "You: let me know what you find",
        "John: will do, probably next month sometime",
    ])),
]


def run_for_backend(backend: str):
    import os
    os.environ["LLM_BACKEND"] = backend

    # force fresh imports so the backend env var takes effect
    for mod in list(sys.modules):
        if mod in ("llm_backend", "route_query", "update_slices", "summary_length"):
            del sys.modules[mod]

    import route_query as rq
    import summary_length as sl

    results = {"backend": backend, "json_calls": [], "summarization": []}

    print(f"\n{'='*70}\nBACKEND: {backend}\n{'='*70}")

    # ---- structured JSON calls ----
    for q in TEST_QUERIES:
        entry = {"query": q}
        try:
            filt = rq.llm_route_filters(q)
            entry["route_filters_ok"] = True
            entry["route_filters"] = filt
        except Exception as e:
            entry["route_filters_ok"] = False
            entry["route_filters_error"] = repr(e)

        try:
            from datetime import datetime
            time_info = rq.llm_time_resolver(q, datetime.now().astimezone())
            entry["time_resolver_ok"] = True
            entry["time_resolver"] = time_info
        except Exception as e:
            entry["time_resolver_ok"] = False
            entry["time_resolver_error"] = repr(e)

        results["json_calls"].append(entry)
        print(f"  [{'OK' if entry.get('route_filters_ok') and entry.get('time_resolver_ok') else 'FAIL'}] {q!r}")

    # ---- summarization length adherence ----
    for label, text in TEST_SUMMARIZATION_INPUTS:
        target, max_out = sl.target_and_max_output(text, "conversation")
        from update_conversations import build_summary_prompt, summarize_conversation
        prompt = build_summary_prompt(text, target_tokens=target)
        summary, _mentions = summarize_conversation(prompt, max_output_tokens=max_out)
        actual_tokens = sl.count_tokens(summary)
        results["summarization"].append({
            "label": label,
            "input_tokens": sl.count_tokens(text),
            "target_tokens": target,
            "actual_tokens": actual_tokens,
            "summary": summary,
        })
        print(f"  [{label}] target={target} actual={actual_tokens}  \"{summary[:80]}\"")

    return results


def summarize_results(openai_res, ollama_res):
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")

    oa_json_ok = sum(1 for e in openai_res["json_calls"] if e.get("route_filters_ok") and e.get("time_resolver_ok"))
    ol_json_ok = sum(1 for e in ollama_res["json_calls"] if e.get("route_filters_ok") and e.get("time_resolver_ok"))
    n = len(openai_res["json_calls"])
    print(f"JSON parse success -- OpenAI: {oa_json_ok}/{n}   Ollama: {ol_json_ok}/{n}")

    print(f"\n{'label':<10}{'input_tok':>11}{'target':>8}{'openai_actual':>15}{'ollama_actual':>15}")
    for oa, ol in zip(openai_res["summarization"], ollama_res["summarization"]):
        print(f"{oa['label']:<10}{oa['input_tokens']:>11}{oa['target_tokens']:>8}{oa['actual_tokens']:>15}{ol['actual_tokens']:>15}")

    print("\n--- Side-by-side summaries ---")
    for oa, ol in zip(openai_res["summarization"], ollama_res["summarization"]):
        print(f"\n[{oa['label']}]")
        print(f"  OpenAI: {oa['summary']}")
        print(f"  Ollama: {ol['summary']}")


if __name__ == "__main__":
    openai_res = run_for_backend("openai")
    ollama_res = run_for_backend("ollama")
    summarize_results(openai_res, ollama_res)

    out_path = "/private/tmp/claude-501/s/547459629493/scratchpad/llm_backend_eval_results.json"
    with open(out_path, "w") as f:
        json.dump({"openai": openai_res, "ollama": ollama_res}, f, indent=2, default=str)
    print(f"\nFull results saved to {out_path}")
