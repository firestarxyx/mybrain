import psycopg2
from psycopg2.extras import RealDictCursor

# ======================================================
# EDIT THIS VALUE ONLY
RESET_ROWID = 179000
# ======================================================

def main():
    print(f"🔄 Resetting messages + metadata to rowid = {RESET_ROWID}")

    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        dbname="mybrain",
        user="mybrain",
        password="mybrain"
    )
    cur = conn.cursor(cursor_factory=RealDictCursor)

    # 1️⃣ Delete all messages
    print("🗑️  Clearing messages table...")
    cur.execute("DELETE FROM messages;")

     # 1️⃣ Delete all conversations
    print("🗑️  Clearing conversations table...")
    cur.execute("DELETE FROM conversations;")

    print("🗑️  Clearing contact_ids table...")
    cur.execute("DELETE FROM contact_ids;")

    cur.execute("DELETE FROM slices")
    cur.execute("DELETE FROM slice_user_embeddings")
    cur.execute("DELETE FROM chats")

    # 2️⃣ Reset ingestion metadata
    print("🔧 Updating system_metadata rows...")

    # last_processed_rowid
    cur.execute("""
        INSERT INTO system_metadata (key, value)
        VALUES ('last_processed_rowid', %s)
        ON CONFLICT (key) DO UPDATE SET value = %s;
    """, (str(RESET_ROWID), str(RESET_ROWID)))

    # last_conversation_created_rowid
    cur.execute("""
        INSERT INTO system_metadata (key, value)
        VALUES ('last_conversation_created_rowid', %s)
        ON CONFLICT (key) DO UPDATE SET value = %s;
    """, (str(RESET_ROWID), str(RESET_ROWID)))

    conn.commit()
    conn.close()

    print("✅ Reset complete.")


if __name__ == "__main__":
    main()