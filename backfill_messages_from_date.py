"""
One-off backfill: ingest iMessage history from chat.db starting at a given
date, independent of the live incremental scraper's last_processed_rowid
cursor (scrape_new_msg.py). Use this to pull in history that predates
whatever rowid the live scraper already caught up to.

After running this, run update_conversations_once() / update_slices_once()
(or run_pipeline.py) to process the newly inserted messages into
conversations and slices.

Usage:
    python3 backfill_messages_from_date.py YYYY-MM-DD

Does NOT touch system_metadata.last_processed_rowid -- this is a separate,
date-filtered pass over chat.db, not a replacement for the rowid-based
incremental scraper.
"""
import datetime
import os
import sys
import sqlite3
from typing import List

from psycopg2.extras import execute_values, RealDictCursor

from db import get_pg_connection
from handle_to_contact import get_canonical_handle_id
from scrape_new_msg import decode_message, get_chat_id

IMSG_CHAT_DB = os.path.expanduser("~/Library/Messages/chat.db")

# Apple timestamps in the `message` table are nanoseconds since 2001-01-01.
APPLE_EPOCH = datetime.datetime(2001, 1, 1)


def date_to_apple_ns(date: datetime.date) -> int:
    delta = datetime.datetime.combine(date, datetime.time.min) - APPLE_EPOCH
    return int(delta.total_seconds() * 1_000_000_000)


def get_messages_since(sqlite_cur: sqlite3.Cursor, since_ns: int) -> List[sqlite3.Row]:
    return sqlite_cur.execute("""
        SELECT
            ROWID,
            text,
            handle_id,
            is_from_me,
            date,
            cache_roomnames,
            attributedBody
        FROM message
        WHERE date >= ?
        ORDER BY ROWID ASC
    """, (since_ns,)).fetchall()


def insert_messages(pg_cur, pg_conn, msgs):
    rows = []
    for m in msgs:
        ts = None
        try:
            ts = APPLE_EPOCH + datetime.timedelta(seconds=m["date"] / 1_000_000_000)
        except Exception:
            pass

        raw_sender = m["handle_id"] if not m["is_from_me"] else 0
        sender = get_canonical_handle_id(raw_sender) if raw_sender != 0 else 0

        decoded_msg = decode_message(m)
        if decoded_msg:
            rows.append((
                m["ROWID"],
                ts,
                decoded_msg,
                sender,
                get_chat_id(m),
                False,
                None,
            ))

    if not rows:
        return 0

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
    pg_conn.commit()
    return len(rows)


def backfill_from_date(date_str: str):
    since_date = datetime.date.fromisoformat(date_str)
    since_ns = date_to_apple_ns(since_date)

    sqlite_conn = sqlite3.connect(f"file:{IMSG_CHAT_DB}?mode=ro", uri=True)
    sqlite_conn.row_factory = sqlite3.Row
    sqlite_cur = sqlite_conn.cursor()

    pg_conn = get_pg_connection()
    pg_cur = pg_conn.cursor(cursor_factory=RealDictCursor)

    rows = get_messages_since(sqlite_cur, since_ns)
    print(f"Found {len(rows)} messages in chat.db on/after {since_date.isoformat()}")

    inserted = insert_messages(pg_cur, pg_conn, rows)
    print(f"Inserted {inserted} rows into messages (ON CONFLICT DO NOTHING for dupes)")

    pg_cur.close()
    pg_conn.close()
    sqlite_conn.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 backfill_messages_from_date.py YYYY-MM-DD")
        sys.exit(1)
    backfill_from_date(sys.argv[1])
