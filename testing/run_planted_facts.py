"""
Runs each planted fact in planted_facts.py through both strategies
(cosine + answer_query, cosine + combined) via debug_query_trace.py's
trace_route_query(), writing one debug log per fact into testing/logs/,
plus a summary.txt with all 10 queries' final answers side by side next
to the expected ground truth for quick eyeballing.

Usage: python3 testing/run_planted_facts.py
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

        sections = []
        trace_a, answer_a, time_a = trace_route_query(query, time_hint, use_zerank=False, use_combined=False)
        sections.append("#" * 80 + "\n# STRATEGY A: cosine + answer_query\n" + "#" * 80 + "\n\n" + trace_a)

        trace_b, answer_b, time_b = trace_route_query(query, time_hint, use_zerank=False, use_combined=True)
        sections.append("#" * 80 + "\n# STRATEGY B: cosine + combined\n" + "#" * 80 + "\n\n" + trace_b)

        log_path = os.path.join(LOG_DIR, f"fact_{i:02d}.txt")
        with open(log_path, "w") as f:
            f.write(f"SOURCE CONVERSATION: {conv_id}\nEXPECTED: {expected}\n\n")
            f.write("\n\n\n".join(sections))

        print(f"  [A] ({time_a:.1f}s): {answer_a}")
        print(f"  [B] ({time_b:.1f}s): {answer_b}")
        print(f"  log written to {log_path}")

        summary_lines.append(
            f"[{i:02d}] query: {query!r}  (conv {conv_id}, time_hint={time_hint!r})\n"
            f"     expected: {expected}\n"
            f"     [A] cosine+answer_query ({time_a:.1f}s): {answer_a}\n"
            f"     [B] cosine+combined     ({time_b:.1f}s): {answer_b}\n"
        )

    summary_path = os.path.join(LOG_DIR, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))

    print(f"\nAll done. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
