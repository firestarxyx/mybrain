from typing import List
from handle_to_contact import lookup_contact_name
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timedelta
import time
from db import get_pg_connection
import embedding_backend
from summary_length import target_and_max_output
from llm_backend import generate as llm_generate
from mention_extraction import parse_summary_and_mentions, resolve_mention_ids

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)

APPLE_EPOCH_NS = 0  # Apple epoch is baseline; offsets not needed for gap logic
ONE_HOUR = timedelta(hours=1)

def apple_ns_to_datetime(ns):
    return datetime(2001,1,1) + timedelta(seconds=ns/1_000_000_000)

# ---------------------------------------------------------
#  CHAT IDENTIFICATION / PARTICIPANTS
# ---------------------------------------------------------


def update_chat_participants(chat_id: str, handle_id: int):
    """
    Ensures that the handle_id is included in the participants array
    for the given chat_id in the chats table.
    """
    # Check if chat exists
    pg_cur.execute("""
        SELECT participants FROM chats WHERE chat_id = %s;
    """, (chat_id,))
    row = pg_cur.fetchone()

    if not row:
        # Create a new chat entry if it doesn't exist
        pg_cur.execute("""
            INSERT INTO chats (chat_id, participants)
            VALUES (%s, ARRAY[%s]::BIGINT[]);
        """, (chat_id, handle_id))
    else:
        participants = row["participants"] or []
        if handle_id not in participants:
            # Add handle_id to participants array
            pg_cur.execute("""
                UPDATE chats
                SET participants = array_append(participants, %s)
                WHERE chat_id = %s;
            """, (handle_id, chat_id))

    PG_CONN.commit()

# ---------------------------------------------------------
#  CONVERSATION CHUNKING
# ---------------------------------------------------------

def update_last_conversation_rowid(new_id):
    pg_cur.execute("""
        INSERT INTO system_metadata(key, value)
        VALUES ('last_conversation_created_rowid', %s)
        ON CONFLICT (key) DO UPDATE SET value = %s
    """, (str(new_id), str(new_id)))

    PG_CONN.commit()

def mark_start_of_convo(msg):
    pg_cur.execute("""
        UPDATE messages
        SET start_of_convo = TRUE
        WHERE message_id = %s;
    """, (msg["rowid"],))
    PG_CONN.commit()


def group_into_conversations(messages: List[dict]) -> List[List[dict]]:
    """
    Given a list of messages sorted descending by date (latest first),
    split into conversations whenever time gap > 1 hour.
    """
    if not messages:
        return []

    # Sort oldest → newest for sequential gap detection
    msgs = sorted(messages, key=lambda m: m["timestamp"])

    conversations = []
    current = [msgs[0]]

    for prev, cur in zip(msgs, msgs[1:]):
        if cur["timestamp"] - prev["timestamp"] > ONE_HOUR:
            conversations.append(current)
            current = [cur]
        else:
            current.append(cur)

    conversations.append(current)
    return conversations

def create_conversation(chat_id, start_time):
    """
    Create a new conversation for a chat, starting at `start_time`.
    Returns the new conversation_id.
    """

    # ensure timestamp is timezone-aware
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=datetime.now().astimezone().tzinfo)

    query = """
        INSERT INTO conversations (chat_id, start_ts)
        VALUES (%s, %s)
        RETURNING conversation_id;
    """

    try:
        print("creating conversation!")
        pg_cur.execute(query, (chat_id, start_time))
        conversation_id = pg_cur.fetchone()["conversation_id"]

        print(chat_id)
        print(start_time)
        print(conversation_id)
        print()

        PG_CONN.commit()
        return conversation_id

    except Exception as e:
        print("❌ Error creating conversation:", e)
        return None
    
def retrieve_messages_of_convo(convo_id):
    pg_cur.execute("""
        SELECT 
            message_id,
            timestamp,
            sender_id,
            text,
            chat_id,
            start_of_convo
        FROM messages
        WHERE conversation_id = %s
        ORDER BY timestamp ASC;
    """, (convo_id,))
    
    return list(pg_cur.fetchall())

def enhance_conversation(rows):
    conversation = ""
    for row in rows:
        sender_name = lookup_contact_name(row["sender_id"]) or "Unknown"
        text = row["text"] or ""
        conversation += f"{sender_name}: {text}\n"
    return conversation


def retrieve_prev_convo_context(chat_id, conversation_id):
    pg_cur.execute("""
        SELECT conversation_id, summary_text
        FROM conversations
        WHERE chat_id = %s AND conversation_id < %s
        ORDER BY conversation_id DESC
        LIMIT 1;
    """, (chat_id, conversation_id))

    prev = pg_cur.fetchone()

    if not prev:
        print("No previous convo!")
        return None

    prev_convo_id = prev["conversation_id"]
    prev_summary = prev["summary_text"]

    prev_messages = retrieve_messages_of_convo(prev_convo_id)
    enhanced_text = enhance_conversation(prev_messages)

    return {
        "conversation_id": prev_convo_id,
        "summary_text": prev_summary,
        "enhanced_messages": enhanced_text
    }

def build_summary_prompt(conversation_text, previous_context=None, target_tokens=None):
    length_instruction = (
        f"Aim for roughly {target_tokens} tokens -- fragments or incomplete "
        "sentences are fine, especially for short exchanges. Do not pad a "
        "brief conversation with extra detail just to reach a length.\n"
        if target_tokens else ""
    )
    prompt = (
        "Summarize the following iMessage conversation.\n"
        "Keep it concise, but retain key decisions, requests, and follow-ups.\n\n"
        "INSTRUCTIONS:\n"
        "1. Check whether the current conversation continues the same topic as the previous one, if previous context is provided.\n"
        "2. Use the previous summary ONLY if it is clearly relevant.\n"
        "3. Use previous raw messages to restore missing references.\n"
        "4. Ignore prior context if the current topic is unrelated.\n"
        "5. Produce a concise but complete summary of ONLY the current conversation.\n"
        "6. Include important decisions, plans, requests, and named entities.\n"
        "7. Do NOT add assumptions or extra interpretation.\n"
        "8. Maintain strict speaker attribution. Do NOT merge or confuse who experienced what.\n"
        "9. Resolve pronouns carefully. If uncertain who a pronoun refers to, state it explicitly instead of guessing.\n"
        "10. Accuracy takes priority over conciseness when they conflict.\n"
        f"11. {length_instruction}"
        "12. Also identify any people mentioned in the conversation who are NOT "
        "senders in it -- i.e. third parties referred to, not participants.\n\n"
        "Return STRICT JSON ONLY in this exact format:\n"
        '{"summary": "...", "mentions": ["Name1", "Name2"]}\n'
        "Rules for the JSON:\n"
        "- \"mentions\" must only include people other than the senders shown below.\n"
        "- If no one else is mentioned, use an empty list: \"mentions\": []\n"
        "- Use double quotes, no trailing commas, no extra keys, no prose outside the JSON.\n"
    )


    if previous_context:
        prompt += "\n\nPrevious relevant conversation summary:\n"
        prompt += previous_context["summary_text"] or "(None)\n"

        prompt += "\nPrevious conversation messages (for context only):\n"
        prompt += previous_context["enhanced_messages"]
        # print("Boom")
        # print()

    prompt += "\n\nCurrent conversation:\n"
    prompt += conversation_text
    prompt += "\n\nSummary:"
    
    return prompt

def summarize_conversation(prompt, max_output_tokens=300):
    """Returns (summary_text, mention_names) -- mention_names is unresolved
    (not yet mapped to handle ids; caller resolves via resolve_mention_ids)."""
    resp = llm_generate(prompt, max_output_tokens=max_output_tokens)
    raw = resp.output_text.strip()
    summary, mentions = parse_summary_and_mentions(raw)
    if summary is None:
        # Malformed/unparseable JSON -- fall back to treating the raw
        # output as the summary itself, with no mentions recorded.
        summary = raw
        mentions = []
    return summary.strip(), mentions

def embed_summary(summary):
    return embedding_backend.embed_document(summary)

def finish_convo(last_msg):
    convo_id = last_msg["conversation_id"]
    chat_id = last_msg["chat_id"]
    # print(convo_id)
    # print(chat_id)
    # print(last_msg["message_id"])
    # print("XXX")
    # print()

    convo_msgs = retrieve_messages_of_convo(convo_id)
    conversation = enhance_conversation(convo_msgs)
    print("Conversation:")
    print(conversation)
    print()
    prev_context = retrieve_prev_convo_context(chat_id, convo_id)
    # print("Prev Convo Context:")
    # print(prev_context)
    # print()
    target_tokens, max_output_tokens = target_and_max_output(conversation, "conversation")
    prompt = build_summary_prompt(conversation, prev_context, target_tokens=target_tokens)
    summary, mention_names = summarize_conversation(prompt, max_output_tokens=max_output_tokens)
    print("Summary:")
    print(summary)
    print()
    summary_embedding = embed_summary(summary)

    participant_ids = {int(m["sender_id"]) for m in convo_msgs}
    mentioned_ids = resolve_mention_ids(mention_names, exclude_ids=participant_ids)
    print("Mentions:", mentioned_ids)
    print()
    print()

    pg_cur.execute("""
        UPDATE conversations
        SET end_ts = %s,
            summary_text = %s,
            summary_embedding = %s,
            mentioned_user_ids = %s
        WHERE conversation_id = %s;
    """, (last_msg["timestamp"], summary, summary_embedding, mentioned_ids, convo_id))

    PG_CONN.commit()

def process_new_messages(new_msgs):
    for msg in new_msgs:
        chat_id = msg["chat_id"]
        msg_ts = msg["timestamp"]

        # get last known message for this chat
        pg_cur.execute("""
            SELECT message_id, timestamp, conversation_id, chat_id
            FROM messages
            WHERE chat_id = %s
            AND message_id < %s
            ORDER BY timestamp DESC
            LIMIT 1
        """, (chat_id, msg["rowid"]))
        last_msg = pg_cur.fetchone()
        
        if not last_msg:
            print("no prior message in chat!")
            # no prior message -> new convo
            convo_id = create_conversation(chat_id, start_time=msg_ts)
            mark_start_of_convo(msg)

        elif msg_ts - last_msg["timestamp"] > ONE_HOUR:
            print("new convo detected, close prior")
            # time gap -> close prior convo
            
            finish_convo(last_msg)

            convo_id = create_conversation(chat_id, start_time=msg_ts)
            mark_start_of_convo(msg)

        else:
            # print("just continuing convo")
            convo_id = last_msg["conversation_id"]

        pg_cur.execute("""
            UPDATE messages 
            SET conversation_id = %s
            WHERE message_id = %s
        """, (convo_id, msg["rowid"]))
        # print("updating messages w convo id")
        update_last_conversation_rowid(msg["rowid"])

        # if msg["rowid"] == 201484:
        #     print("RIP")
        #     time.sleep(60000)

    if new_msgs:
        update_last_conversation_rowid(new_msgs[-1]["rowid"])
    print("done!")
    PG_CONN.commit()

def get_open_conversations():
    pg_cur.execute("""
        SELECT conversation_id, chat_id, start_ts
        FROM conversations
        WHERE end_ts IS NULL;
    """)
    return list(pg_cur.fetchall())

def check_for_stale_conversations():
    open_convos = get_open_conversations()
    if not open_convos:
        return

    for convo in open_convos:
        convo_id = convo["conversation_id"]

        # Fetch latest message in this conversation
        pg_cur.execute("""
            SELECT message_id, timestamp, conversation_id, chat_id
            FROM messages
            WHERE conversation_id = %s
            ORDER BY timestamp DESC
            LIMIT 1;
        """, (convo_id,))
        last_msg = pg_cur.fetchone()

        if not last_msg:
            # Should never happen, but safe fallback
            continue

        # If the last message is older than 1 hour → end conversation
        if datetime.now().astimezone() - last_msg["timestamp"] > ONE_HOUR:
            print(f"Stale conversation detected → closing convo {convo_id}")
            finish_convo(last_msg)


def get_last_rowid():
    pg_cur.execute("""
        SELECT value FROM system_metadata
        WHERE key = 'last_conversation_created_rowid'
    """)
    result = pg_cur.fetchone()
    return int(result["value"]) if result else 0

def get_last_messages_postgres(last_rowid):
    pg_cur.execute("""
        SELECT 
            message_id,
            chat_id,
            timestamp,
            text,
            sender_id
        FROM messages
        WHERE message_id > %s
        ORDER BY message_id ASC;
    """, (last_rowid,))
    
    return pg_cur.fetchall()

def retrieve_new_messages():
    last_row_id = get_last_rowid()
    rows = get_last_messages_postgres(last_row_id)

    new_msgs = []

    for r in rows:
        update_chat_participants(r["chat_id"], r["sender_id"])

        msg_obj = {
            "rowid": r["message_id"],
            "text": r["text"],
            "timestamp": r["timestamp"],
            "handle_id": r["sender_id"],
            "chat_id": r["chat_id"]
        }

        new_msgs.append(msg_obj)

    return new_msgs

def update_conversations_db():
    while True:
        new_msgs = retrieve_new_messages()
        print(len(new_msgs))
        process_new_messages(new_msgs)

        # NEW: check stale convos every loop
        check_for_stale_conversations()

        time.sleep(60)

def update_conversations_once():
    new_msgs = retrieve_new_messages()
    if new_msgs:
        process_new_messages(new_msgs)
    check_for_stale_conversations()



if __name__ == "__main__":
    update_conversations_db()