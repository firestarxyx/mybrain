"""
Loads synthetic_messages.json (produced by gen_synthetic_data.py) into Postgres,
then runs the real ingestion pipeline (conversation chunking, slice creation,
summarization/mention-extraction) against it -- same code path as real data,
just pointed at the synthetic corpus so routing can be evaluated end-to-end.

Wipes and reloads messages/conversations/slices/slice_user_embeddings each
run (synthetic data is meant to be regenerated/reloaded freely, unlike real
message history).
"""

import json
import sys
from pathlib import Path
from psycopg2.extras import execute_values, RealDictCursor

from db import get_pg_connection

MESSAGES_PATH = Path("synthetic_messages.json")
WORLD_STATE_PATH = Path("synthetic_world_state.json")


def load_world_state():
    return json.loads(WORLD_STATE_PATH.read_text())


def wipe_synthetic_tables(cur):
    print("Wiping existing conversations/slices/messages/chats (synthetic reload)...")
    cur.execute("DELETE FROM slice_user_embeddings;")
    cur.execute("DELETE FROM slices;")
    cur.execute("DELETE FROM messages;")
    cur.execute("DELETE FROM conversations;")
    cur.execute("DELETE FROM chats;")
    cur.execute("DELETE FROM contact_ids;")
    cur.execute("""
        UPDATE system_metadata SET value = '0'
        WHERE key IN ('last_processed_rowid', 'last_conversation_created_rowid');
    """)


def seed_chats_and_contacts(cur, world_state):
    # Live schema has drifted from setup_db.py and lacks a unique constraint
    # on chats.chat_id, so ON CONFLICT isn't usable here -- this runs right
    # after wipe_synthetic_tables() deletes all chats/contact_ids rows anyway,
    # so a plain insert is equivalent and avoids depending on that constraint.
    char_lookup = {c["id"]: c["name"] for c in world_state["characters"]}

    for chat in world_state["chats"]:
        cur.execute("""
            INSERT INTO chats (chat_id, participants)
            VALUES (%s, %s);
        """, (chat["chat_id"], chat["participants"]))

    for cid, name in char_lookup.items():
        cur.execute("""
            INSERT INTO contact_ids (contact_name, canonical_handle_id)
            VALUES (%s, %s);
        """, (name, cid))


def load_messages(cur, messages):
    rows = [
        (
            m["message_id"],
            m["timestamp"],
            m["text"],
            m["sender_id"],
            m["chat_id"],
            m["start_of_convo"],
            m["conversation_id"],
        )
        for m in messages
    ]
    execute_values(cur, """
        INSERT INTO messages (
            message_id, timestamp, text, sender_id, chat_id, start_of_convo, conversation_id
        )
        VALUES %s
        ON CONFLICT (message_id) DO NOTHING;
    """, rows)


def main():
    if not MESSAGES_PATH.exists():
        print(f"ERROR: {MESSAGES_PATH} not found -- run gen_synthetic_data.py first.")
        sys.exit(1)

    messages = json.loads(MESSAGES_PATH.read_text())
    world_state = load_world_state()

    conn = get_pg_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)

    wipe_synthetic_tables(cur)
    seed_chats_and_contacts(cur, world_state)
    load_messages(cur, messages)
    conn.commit()

    print(f"Loaded {len(messages)} messages, {len(world_state['chats'])} chats, "
          f"{len(world_state['characters'])} contacts.")
    print("Next: run update_conversations.update_conversations_once(), then "
          "update_slices.update_slices_once() (repeat the slice step until no "
          "more slices finalize) to build conversations/slices/mentions.")


if __name__ == "__main__":
    main()
