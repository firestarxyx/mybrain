"""
Synthetic conversation generator for evaluation.

Produces a corpus shaped exactly like the `messages` table (message_id, timestamp,
text, sender_id, chat_id), generated week-by-week via a local Ollama model, with
hand-authored "planted facts" that serve as ground truth for retrieval evaluation.

Design:
  - world_state.json holds the cast of characters, chat groups, and planted facts
    (each with the week it should appear and the known-correct answer). You edit
    this by hand -- it is the source of truth for evaluation, not LLM output.
  - For each week, the model gets a compact summary of prior state (recent events,
    ongoing threads) and is asked to produce one week of realistic multi-chat
    messages, naturally weaving in that week's planted facts plus plausible noise.
  - Output messages are written directly as JSON matching the messages schema,
    ready to load into Postgres via a thin loader (not included here -- same
    shape as what scrape_new_msg.py produces, so it can reuse insert_messages()).
"""

import json
import random
import requests
from datetime import datetime, timedelta
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.1:8b"

WORLD_STATE_PATH = Path("synthetic_world_state.json")
OUTPUT_PATH = Path("synthetic_messages.json")


# ============================================================
# WORLD STATE (hand-authored seed -- edit this to control ground truth)
# ============================================================

DEFAULT_WORLD_STATE = {
    "characters": [
        {"id": 1, "name": "Sarah", "relationship": "close friend"},
        {"id": 2, "name": "Mike", "relationship": "college roommate"},
        {"id": 3, "name": "Priya", "relationship": "coworker"},
        {"id": 4, "name": "Jordan", "relationship": "sibling"},
        {"id": 5, "name": "Alex", "relationship": "friend from group chat"},
    ],
    "chats": [
        {"chat_id": "dm_sarah", "participants": [0, 1], "type": "dm"},
        {"chat_id": "dm_mike", "participants": [0, 2], "type": "dm"},
        {"chat_id": "dm_priya", "participants": [0, 3], "type": "dm"},
        {"chat_id": "dm_jordan", "participants": [0, 4], "type": "dm"},
        {"chat_id": "group_friends", "participants": [0, 1, 2, 5], "type": "group"},
    ],
    # Each fact: planted in `week`, with a `query` you'll later ask the system
    # and the `answer` you already know is correct. `mentioned_by` can differ
    # from `about` to test the mention/reference gap (person discussed by
    # someone else, not the person themself).
    "planted_facts": [
        {
            "week": 1,
            "chat_id": "dm_sarah",
            "about": "Sarah",
            "mentioned_by": "Sarah",
            "fact": "Sarah confirms she's moving apartments on March 15th",
            "query": "When is Sarah moving apartments?",
            "answer": "March 15th",
        },
        {
            "week": 2,
            "chat_id": "group_friends",
            "about": "Mike",
            "mentioned_by": "Alex",
            "fact": "Alex mentions to the group that Mike got a new job offer at a startup, but Mike himself doesn't post about it this week",
            "query": "What's going on with Mike's job situation?",
            "answer": "Mike got a new job offer at a startup (mentioned by Alex, not Mike directly)",
        },
        {
            "week": 3,
            "chat_id": "dm_jordan",
            "about": "Jordan",
            "mentioned_by": "Jordan",
            "fact": "Jordan asks to borrow $200 for car repairs, to be paid back next month",
            "query": "Did Jordan ask to borrow money? How much and why?",
            "answer": "$200, for car repairs",
        },
        {
            "week": 4,
            "chat_id": "dm_priya",
            "about": "Priya",
            "mentioned_by": "Priya",
            "fact": "Priya mentions she's presenting at a conference in Austin the week of the 20th",
            "query": "Where and when is Priya's conference?",
            "answer": "Austin, week of the 20th",
        },
    ],
}


def load_world_state():
    if WORLD_STATE_PATH.exists():
        return json.loads(WORLD_STATE_PATH.read_text())
    WORLD_STATE_PATH.write_text(json.dumps(DEFAULT_WORLD_STATE, indent=2))
    return DEFAULT_WORLD_STATE


# ============================================================
# GENERATION
# ============================================================

def call_ollama(prompt: str) -> str:
    resp = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.9},
    }, timeout=180)
    resp.raise_for_status()
    return resp.json()["response"]


def build_week_prompt(world_state, week_num, chat, facts_this_chat, running_summary,
                       day_range=(0, 6), target_count=(40, 70)):
    participants = chat["participants"]
    char_lookup = {c["id"]: c["name"] for c in world_state["characters"]}
    participant_names = ["You" if p == 0 else char_lookup.get(p, f"User{p}") for p in participants]

    fact_instructions = ""
    if facts_this_chat:
        fact_lines = "\n".join(f"- {f['fact']}" for f in facts_this_chat)
        fact_instructions = (
            f"\nIMPORTANT: naturally weave in these specific facts somewhere in the conversation "
            f"(don't make them the only topic, surround them with normal chat):\n{fact_lines}\n"
        )

    day_lo, day_hi = day_range
    cnt_lo, cnt_hi = target_count

    return f"""You are generating realistic iMessage-style text conversations for a synthetic dataset.

Participants in this chat: {", ".join(participant_names)}
Chat type: {chat["type"]}
Week: {week_num}

Recent context (what's happened before, for continuity): {running_summary or "(start of corpus, no prior context)"}
{fact_instructions}
Generate {cnt_lo}-{cnt_hi} messages for this chat, covering days {day_lo} through {day_hi} of the week,
spread across SEVERAL SEPARATE short conversations with natural time gaps between them (hours apart,
not one long thread). Include normal mundane texting (plans, jokes, check-ins, reactions, random updates,
memes, complaints, logistics) alongside anything from the fact list above -- most conversations should
have NOTHING to do with the planted facts. Keep messages SHORT and casual, like real texts -- fragments,
abbreviations, no formal sentences. Vary message length realistically (many should be just a few words).

Output STRICT JSON, a list of objects, each with:
  "sender": one of [{", ".join(repr(n) for n in participant_names)}]
  "text": the message text
  "day_offset": integer {day_lo}-{day_hi}
  "minute_offset": integer 0-1439 (minute within that day)

Output ONLY the JSON list, no other text."""


def generate_week(world_state, week_num, running_summaries):
    """Generate all chats' messages for one week. Returns list of raw message dicts."""
    facts_by_chat = {}
    for f in world_state["planted_facts"]:
        if f["week"] == week_num:
            facts_by_chat.setdefault(f["chat_id"], []).append(f)

    all_messages = []
    char_lookup = {c["name"]: c["id"] for c in world_state["characters"]}

    for chat in world_state["chats"]:
        chat_facts = facts_by_chat.get(chat["chat_id"], [])
        # split the week into two halves so each call targets a smaller, more
        # reliable output size instead of asking for the whole week at once
        half_windows = [(0, 3), (4, 6)]
        chat_running_summary = running_summaries.get(chat["chat_id"], "")

        for half_idx, day_range in enumerate(half_windows):
            # only pass facts to whichever half naturally fits (both halves get them
            # if unspecified, so the model has flexibility -- default to first half)
            facts_this_half = chat_facts if half_idx == 0 else []

            prompt = build_week_prompt(
                world_state, week_num, chat, facts_this_half, chat_running_summary,
                day_range=day_range, target_count=(40, 70),
            )
            raw = call_ollama(prompt)
            try:
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("```")[1]
                    if cleaned.startswith("json"):
                        cleaned = cleaned[4:]
                msgs = json.loads(cleaned)
            except (json.JSONDecodeError, IndexError) as e:
                print(f"  [WARN] failed to parse week {week_num} chat {chat['chat_id']} half {half_idx}: {e}")
                continue

            for m in msgs:
                sender_name = m.get("sender", "")
                sender_id = 0 if sender_name == "You" else char_lookup.get(sender_name)
                if sender_id is None:
                    continue
                all_messages.append({
                    "chat_id": chat["chat_id"],
                    "sender_id": sender_id,
                    "text": m.get("text", ""),
                    "day_offset": m.get("day_offset", day_range[0]),
                    "minute_offset": m.get("minute_offset", 0),
                    "week": week_num,
                })

            if msgs:
                chat_running_summary = " | ".join(
                    f"{m.get('sender','?')}: {m.get('text','')}" for m in msgs[-5:]
                )

            print(f"  week {week_num} / {chat['chat_id']} / days {day_range}: {len(msgs)} messages")

        running_summaries[chat["chat_id"]] = chat_running_summary

        print(f"  week {week_num} / {chat['chat_id']}: {len(msgs)} messages generated")

    return all_messages


def assign_timestamps(messages, corpus_start: datetime):
    out = []
    for i, m in enumerate(messages):
        week_start = corpus_start + timedelta(weeks=m["week"] - 1)
        ts = week_start + timedelta(days=m["day_offset"], minutes=m["minute_offset"])
        out.append({
            "message_id": i + 1,
            "timestamp": ts.isoformat(),
            "text": m["text"],
            "sender_id": m["sender_id"],
            "chat_id": m["chat_id"],
            "start_of_convo": False,
            "conversation_id": None,
        })
    out.sort(key=lambda r: r["timestamp"])
    for i, r in enumerate(out):
        r["message_id"] = i + 1
    return out


def main(num_weeks=4):
    world_state = load_world_state()
    running_summaries = {}
    all_raw_messages = []

    for week_num in range(1, num_weeks + 1):
        print(f"\n=== Generating week {week_num}/{num_weeks} ===")
        week_msgs = generate_week(world_state, week_num, running_summaries)
        all_raw_messages.extend(week_msgs)

    corpus_start = datetime(2026, 1, 1)
    final_messages = assign_timestamps(all_raw_messages, corpus_start)

    OUTPUT_PATH.write_text(json.dumps(final_messages, indent=2))
    print(f"\nWrote {len(final_messages)} messages to {OUTPUT_PATH}")
    print(f"World state (characters, chats, planted facts + ground-truth answers): {WORLD_STATE_PATH}")


if __name__ == "__main__":
    import sys
    n_weeks = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    main(n_weeks)
