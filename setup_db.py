"""
setup_database.py
Script to initialize the Postgres database with all required tables.
Run this once to set up the database schema.
"""

from db import get_pg_connection

def setup_database():
    conn = get_pg_connection()
    cur = conn.cursor()
    
    try:
        print("🔧 Enabling pgvector extension...")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        
        print("📊 Creating system_metadata table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS system_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        
        print("🗣️  Creating conversations table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id BIGSERIAL PRIMARY KEY,
                chat_id TEXT NOT NULL,
                start_ts TIMESTAMP WITH TIME ZONE NOT NULL,
                end_ts TIMESTAMP WITH TIME ZONE,
                summary_text TEXT,
                summary_embedding vector(768),
                mentioned_user_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[]
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_conversations_mentioned_user_ids ON conversations USING GIN(mentioned_user_ids);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_conversations_chat_id ON conversations(chat_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_conversations_start_ts ON conversations(start_ts);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_conversations_end_ts ON conversations(end_ts);")
        
        print("💬 Creating messages table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                message_id BIGINT PRIMARY KEY,
                timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
                text TEXT NOT NULL,
                sender_id BIGINT NOT NULL,
                chat_id TEXT NOT NULL,
                start_of_convo BOOLEAN NOT NULL DEFAULT FALSE,
                conversation_id BIGINT,
                CONSTRAINT fk_conversation 
                    FOREIGN KEY (conversation_id) 
                    REFERENCES conversations(conversation_id) 
                    ON DELETE SET NULL
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON messages(timestamp);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_sender_id ON messages(sender_id);")
        
        print("👥 Creating chats table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chats (
                chat_id TEXT PRIMARY KEY,
                participants BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[]
            );
        """)
        
        print("📅 Creating slices table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS slices (
                slice_id BIGSERIAL PRIMARY KEY,
                slice_type TEXT NOT NULL CHECK (slice_type IN ('day', 'week', 'month')),
                start_ts TIMESTAMP WITH TIME ZONE NOT NULL,
                end_ts TIMESTAMP WITH TIME ZONE NOT NULL,
                canonical BOOLEAN NOT NULL DEFAULT FALSE,
                parent_slice_id BIGINT,
                summary_text TEXT,
                summary_embedding vector(768),
                finalized BOOLEAN NOT NULL DEFAULT FALSE,
                mentioned_user_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::BIGINT[],
                UNIQUE(slice_type, start_ts, end_ts),
                CONSTRAINT fk_parent_slice
                    FOREIGN KEY (parent_slice_id)
                    REFERENCES slices(slice_id)
                    ON DELETE SET NULL
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slices_type ON slices(slice_type);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slices_start_ts ON slices(start_ts);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slices_end_ts ON slices(end_ts);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slices_canonical ON slices(canonical);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slices_parent_slice_id ON slices(parent_slice_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slices_mentioned_user_ids ON slices USING GIN(mentioned_user_ids);")
        
        print("👤 Creating slice_user_embeddings table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS slice_user_embeddings (
                slice_user_embedding_id BIGSERIAL PRIMARY KEY,
                slice_id BIGINT NOT NULL,
                user_id BIGINT NOT NULL,
                summary_text TEXT NOT NULL,
                summary_embedding vector(768) NOT NULL,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                CONSTRAINT fk_slice 
                    FOREIGN KEY (slice_id) 
                    REFERENCES slices(slice_id) 
                    ON DELETE CASCADE,
                UNIQUE(slice_id, user_id)
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slice_user_embeddings_slice_id ON slice_user_embeddings(slice_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_slice_user_embeddings_user_id ON slice_user_embeddings(user_id);")
        
        print("📇 Creating contact_ids table...")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS contact_ids (
                contact_name TEXT PRIMARY KEY,
                canonical_handle_id BIGINT NOT NULL,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_contact_ids_handle ON contact_ids(canonical_handle_id);")
        
        print("⚙️  Initializing system_metadata...")
        cur.execute("""
            INSERT INTO system_metadata (key, value)
            VALUES 
                ('last_processed_rowid', '0'),
                ('last_conversation_created_rowid', '0')
            ON CONFLICT (key) DO NOTHING;
        """)
        
        conn.commit()
        print("✅ Database setup complete!")
        
    except Exception as e:
        conn.rollback()
        print(f"❌ Error setting up database: {e}")
        raise
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    setup_database()

