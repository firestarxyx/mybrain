"""
Partial DB reset script.

Deletes all data at or after a given cutoff timestamp and
rewinds system_metadata rowids accordingly.

USAGE:
    python partial_reset_db.py

EDIT THE CUTOFF_TS BELOW BEFORE RUNNING.
"""

from datetime import datetime
from psycopg2.extras import RealDictCursor
from db import get_pg_connection

# ============================================================
# CONFIG — EDIT THIS
# ============================================================

CUTOFF_TS = datetime.fromisoformat("2026-01-09 19:59:30.804713+00")

# ============================================================
# DB SETUP
# ============================================================

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)


def main():
    print("=== PARTIAL RESET START ===")
    print(f"Cutoff timestamp: {CUTOFF_TS.isoformat()}\n")

    try:
        # ----------------------------------------------------
        # 1) Find slices to delete
        # ----------------------------------------------------
        pg_cur.execute(
            """
            SELECT slice_id
            FROM slices
            WHERE end_ts >= %s;
            """,
            (CUTOFF_TS,),
        )
        rows = pg_cur.fetchall()
        slice_ids = [r["slice_id"] for r in rows]

        print(f"Slices to delete: {len(slice_ids)}")

        if slice_ids:
            pg_cur.execute(
                """
                DELETE FROM slices
                WHERE slice_id = ANY(%s);
                """,
                (slice_ids,),
            )

        # ----------------------------------------------------
        # 2) Delete slice_user_embeddings
        # ----------------------------------------------------
        if slice_ids:
            pg_cur.execute(
                """
                DELETE FROM slice_user_embeddings
                WHERE slice_id = ANY(%s);
                """,
                (slice_ids,),
            )
            print("Deleted slice_user_embeddings")

        # ----------------------------------------------------
        # 3) Delete messages >= cutoff
        # ----------------------------------------------------
        pg_cur.execute(
            """
            DELETE FROM messages
            WHERE timestamp >= %s;
            """,
            (CUTOFF_TS,),
        )
        print("Deleted messages >= cutoff")

        # ----------------------------------------------------
        # 4) Delete conversations >= cutoff
        # ----------------------------------------------------
        pg_cur.execute(
            """
            DELETE FROM conversations
            WHERE end_ts >= %s;
            """,
            (CUTOFF_TS,),
        )
        print("Deleted conversations >= cutoff")

        # ----------------------------------------------------
        # 5) Find latest message_id BEFORE cutoff
        # ----------------------------------------------------
        pg_cur.execute(
            """
            SELECT MAX(message_id) AS max_id
            FROM messages
            WHERE timestamp < %s;
            """,
            (CUTOFF_TS,),
        )
        row = pg_cur.fetchone()
        last_message_id = row["max_id"]

        if last_message_id is None:
            raise RuntimeError(
                "No messages exist before cutoff — cannot rewind system_metadata."
            )

        print(f"Rewinding system_metadata to message_id={last_message_id}")

        # ----------------------------------------------------
        # 6) Update system_metadata
        # ----------------------------------------------------
        pg_cur.execute(
            """
            UPDATE system_metadata
            SET value = %s
            WHERE key IN (
                'last_processed_rowid',
                'last_conversation_created_rowid'
            );
            """,
            (str(last_message_id),),
        )

        # ----------------------------------------------------
        # COMMIT
        # ----------------------------------------------------
        PG_CONN.commit()
        print("\n=== PARTIAL RESET COMPLETE ===")

    except Exception as e:
        PG_CONN.rollback()
        print("\n!!! ERROR — ROLLING BACK !!!")
        raise

    finally:
        pg_cur.close()
        PG_CONN.close()


if __name__ == "__main__":
    main()
