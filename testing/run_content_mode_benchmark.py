"""
Benchmarks strategy B (cosine + combined) on the 10 planted facts under two
per-candidate filter content modes: "conversation" (raw transcript only,
current default) vs "conversation+summary" (raw transcript plus the
summarizer's resolved-reference summary appended). Only strategy B is run
-- content_mode has no effect on strategy A, which doesn't use
candidate_body() at all.

Usage: python3 testing/run_content_mode_benchmark.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from debug_query_trace import trace_route_query
from planted_facts import PLANTED_FACTS

LOG_DIR = os.path.join("testing", "logs")


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    summary_lines = []

    for i, fact in enumerate(PLANTED_FACTS, start=1):
        query = fact["query"]
        time_hint = fact["time_hint"]
        expected = fact["expected"]
        conv_id = fact["conversation_id"]

        print(f"\n[{i}/{len(PLANTED_FACTS)}] {query!r} (time_hint={time_hint!r}, source conv {conv_id})")

        trace_raw, answer_raw, time_raw = trace_route_query(
            query, time_hint, use_zerank=False, use_combined=True, content_mode="conversation",
        )
        trace_cs, answer_cs, time_cs = trace_route_query(
            query, time_hint, use_zerank=False, use_combined=True, content_mode="conversation+summary",
        )

        log_path = os.path.join(LOG_DIR, f"content_mode_{i:02d}.txt")
        with open(log_path, "w") as f:
            f.write(f"SOURCE CONVERSATION: {conv_id}\nEXPECTED: {expected}\n\n")
            f.write("#" * 80 + "\n# conversation only\n" + "#" * 80 + "\n\n" + trace_raw)
            f.write("\n\n\n")
            f.write("#" * 80 + "\n# conversation+summary\n" + "#" * 80 + "\n\n" + trace_cs)

        print(f"  [raw]      ({time_raw:.1f}s): {answer_raw}")
        print(f"  [conv+sum] ({time_cs:.1f}s): {answer_cs}")
        print(f"  log written to {log_path}")

        summary_lines.append(
            f"[{i:02d}] query: {query!r}  (conv {conv_id}, time_hint={time_hint!r})\n"
            f"     expected:  {expected}\n"
            f"     [raw]      ({time_raw:.1f}s): {answer_raw}\n"
            f"     [conv+sum] ({time_cs:.1f}s): {answer_cs}\n"
        )

    summary_path = os.path.join(LOG_DIR, "content_mode_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))

    print(f"\nAll done. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
