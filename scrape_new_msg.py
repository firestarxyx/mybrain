import datetime
import os
import sqlite3
from typing import Dict, List, Any
from typedstream.stream import TypedStreamReader
from psycopg2.extras import execute_values
import time
import psycopg2
from psycopg2.extras import RealDictCursor
from db import get_pg_connection
from handle_to_contact import get_canonical_handle_id

IMSG_CHAT_DB = os.path.expanduser("~/Library/Messages/chat.db")
APPLE_EPOCH_NS = 0  # Apple epoch is baseline; offsets not needed for gap logic
ONE_HOUR_NS = 3_600_000_000_000

sqlite_conn = sqlite3.connect(IMSG_CHAT_DB)
sqlite_conn.row_factory = sqlite3.Row
sqlite_cur = sqlite_conn.cursor()

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)

# ---------------------------------------------------------
#  DECODERS
# ---------------------------------------------------------

def decode_typedstream(blob: bytes) -> str | None:
    """Decode Apple's proprietary typedstream format (outgoing messages)."""
    if not blob:
        return None

    try:
        reader = TypedStreamReader.from_data(blob)
    except Exception:
        return None

    # First bytes-type event is typically the text.
    for event in reader:
        if isinstance(event, bytes):
            for encoding in ("utf-8", "utf-16", "ascii"):
                try:
                    return event.decode(encoding)
                except Exception:
                    pass
    return None


def decode_message(row: sqlite3.Row) -> str | None:
    """Decode all messages by trying attributedBody first, then falling back to text."""
    # Try to decode from attributedBody if it exists
    if row["attributedBody"]:
        decoded = decode_typedstream(row["attributedBody"])
        if decoded:
            return decoded
    # Fall back to text field
    return row["text"]


# ---------------------------------------------------------
#  DATABASE ACCESS
# ---------------------------------------------------------

def get_chat_id(row: sqlite3.Row) -> str:
    """
    Create chat_id:
    - DM: handle_id + "_1"
    - Groupchat: cache_roomnames
    """
    handle_id = str(row["handle_id"]) if row["handle_id"] is not None else "unknown"
    room = row["cache_roomnames"]

    if room:
        return room
    return f"{handle_id}"

def get_last_rowid():
    pg_cur.execute("""
        SELECT value FROM system_metadata
        WHERE key = 'last_processed_rowid'
    """)
    result = pg_cur.fetchone()
    return int(result["value"]) if result else 0


def set_last_rowid(new_id):
    pg_cur.execute("""
        UPDATE system_metadata
        SET value = %s
        WHERE key = 'last_processed_rowid'
    """, (str(new_id),))
    PG_CONN.commit()


def get_last_messages(last_row_id: int) -> List[sqlite3.Row]:
    """Fetch the last num_msgs rows from message table."""

    rows = sqlite_cur.execute("""
        SELECT
            ROWID,
            text,
            handle_id,
            is_from_me,
            date,
            cache_roomnames,
            attributedBody
        FROM message
        WHERE ROWID > ?
        ORDER BY ROWID ASC
    """, (last_row_id,)).fetchall()
    return rows


def insert_messages(msgs):
    """
    Insert a batch of iMessage rows into Postgres.
    `msgs` is a list of sqlite3.Row objects.
    """

    rows = []
    for m in msgs:
        # Normalize Apple timestamp
        # Apple timestamps = seconds since 2001-01-01
        ts = None
        try:
            ts = datetime.datetime(2001,1,1) + datetime.timedelta(seconds=m["date"]/1_000_000_000)
        except:
            pass

        raw_sender = m["handle_id"] if not m["is_from_me"] else 0
        # Map to canonical handle_id if not from user
        if raw_sender != 0:
            sender = get_canonical_handle_id(raw_sender)
        else:
            sender = 0
        
        decoded_msg = decode_message(m)
        # print(sender)
        # print(decoded_msg)

        if decoded_msg:
            rows.append((
                m["ROWID"],
                ts,
                decode_message(m),
                sender,
                get_chat_id(m),
                False,
                None
            ))


    execute_values(pg_cur, """
        INSERT INTO messages (
            message_id,
            timestamp,
            text,
            sender_id,
            chat_id,
            start_of_convo,
            conversation_id
        )
        VALUES %s
        ON CONFLICT (message_id) DO NOTHING;
    """, rows)
    PG_CONN.commit()



# ---------------------------------------------------------
#  MASTER FUNCTION
# ---------------------------------------------------------

def update_messages_db():
    while True:
        last_row_id = get_last_rowid()
        rows = get_last_messages(last_row_id)
        if rows:
            insert_messages(rows)
            set_last_rowid(rows[-1]["ROWID"])

        time.sleep(60)

def update_messages_once():
    last_row_id = get_last_rowid()
    rows = get_last_messages(last_row_id)
    if rows:
        insert_messages(rows)
        set_last_rowid(rows[-1]["ROWID"])


# ---------------------------------------------------------
#  EXAMPLE RUN
# ---------------------------------------------------------

if __name__ == "__main__":
    update_messages_db()
