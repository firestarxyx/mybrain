"""
Debug helper: runs the retrieval step only (route_query) and prints exactly
which conversations/slices were selected as evidence, before any answer
is generated -- so you can see what the system "thinks" is relevant.
"""

import sys
from route_query import route_query, answer_query

def inspect(query: str, time_hint: str = "", top_k: int = 5, beam_width: int = 3):
    routing = route_query(query=query, top_k=top_k, beam_width=beam_width, time_hint=time_hint)

    print("=" * 70)
    print(f"QUERY: {query!r}")
    print(f"time_hint: {time_hint!r}")
    print(f"resolved time_info: {routing['time_info']}")
    print(f"user_focus: {routing['user_focus']}  target_user: {routing['target_user']}")
    print("=" * 70)

    for i, convo in enumerate(routing["top_k_conversations"], 1):
        print(f"\n--- Retrieved conversation {i} (score={convo['score']:.4f}) ---")
        print(f"conversation_id: {convo['conversation_id']}")
        print(convo["conversation_text"])

    print("\n" + "=" * 70)
    print("slice_paths (day/week/month ancestors of the retrieved conversations):")
    print(routing["slice_paths"])
    print("=" * 70)

    return routing


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else input("Query: ")
    time_hint = sys.argv[2] if len(sys.argv) > 2 else input("Time hint (enter to skip): ")
    routing = inspect(query, time_hint)

    print("\nGenerating final answer...\n")
    answer = answer_query(query, time_hint)
    print("FINAL ANSWER:")
    print(answer)
