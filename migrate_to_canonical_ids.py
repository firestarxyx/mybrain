"""
migrate_to_canonical_ids.py
Migration script to update existing sender_id and user_id values to use canonical IDs.

This script:
1. Builds the canonical ID mappings (populates contact_ids table if needed)
2. Updates all messages.sender_id to canonical IDs
3. Updates all slice_user_embeddings.user_id to canonical IDs
"""

from db import get_pg_connection
from psycopg2.extras import RealDictCursor
from handle_to_contact import build_lookup, get_canonical_handle_id

def migrate_to_canonical_ids():
    """Migrate all existing sender_id and user_id values to canonical IDs."""
    conn = get_pg_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    try:
        print("🔄 Starting migration to canonical IDs...")
        
        # Step 1: Build lookup to ensure contact_ids table is populated
        print("\n📋 Step 1: Building contact mappings...")
        build_lookup()
        print("   ✓ Contact mappings ready")
        
        # Step 2: Get all unique sender_ids from messages
        print("\n📊 Step 2: Analyzing messages table...")
        cur.execute("SELECT DISTINCT sender_id FROM messages WHERE sender_id != 0;")
        message_sender_ids = [row["sender_id"] for row in cur.fetchall()]
        print(f"   Found {len(message_sender_ids)} unique sender_ids to migrate")
        
        # Step 3: Update messages.sender_id to canonical IDs
        print("\n💬 Step 3: Updating messages.sender_id...")
        updated_messages = 0
        for sender_id in message_sender_ids:
            canonical_id = get_canonical_handle_id(sender_id)
            if canonical_id != sender_id:
                cur.execute("""
                    UPDATE messages
                    SET sender_id = %s
                    WHERE sender_id = %s;
                """, (canonical_id, sender_id))
                count = cur.rowcount
                updated_messages += count
                if count > 0:
                    print(f"   Updated {count} messages: {sender_id} → {canonical_id}")
        
        print(f"   ✓ Updated {updated_messages} message records")
        
        # Step 4: Get all unique user_ids from slice_user_embeddings
        print("\n📊 Step 4: Analyzing slice_user_embeddings table...")
        cur.execute("SELECT DISTINCT user_id FROM slice_user_embeddings;")
        slice_user_ids = [row["user_id"] for row in cur.fetchall()]
        print(f"   Found {len(slice_user_ids)} unique user_ids to migrate")
        
        # Step 5: Update slice_user_embeddings.user_id to canonical IDs
        print("\n👤 Step 5: Updating slice_user_embeddings.user_id...")
        updated_slices = 0
        for user_id in slice_user_ids:
            canonical_id = get_canonical_handle_id(user_id)
            if canonical_id != user_id:
                # Check if canonical_id already exists for this slice
                cur.execute("""
                    SELECT slice_id FROM slice_user_embeddings
                    WHERE slice_id IN (
                        SELECT slice_id FROM slice_user_embeddings WHERE user_id = %s
                    ) AND user_id = %s;
                """, (user_id, canonical_id))
                existing = cur.fetchall()
                
                if existing:
                    # Canonical ID already exists - we need to merge or handle duplicates
                    # For now, we'll update the old user_id to canonical_id
                    # If there's a conflict on (slice_id, user_id), we'll skip that row
                    cur.execute("""
                        UPDATE slice_user_embeddings
                        SET user_id = %s
                        WHERE user_id = %s
                        AND NOT EXISTS (
                            SELECT 1 FROM slice_user_embeddings s2
                            WHERE s2.slice_id = slice_user_embeddings.slice_id
                            AND s2.user_id = %s
                        );
                    """, (canonical_id, user_id, canonical_id))
                else:
                    # No conflict - safe to update
                    cur.execute("""
                        UPDATE slice_user_embeddings
                        SET user_id = %s
                        WHERE user_id = %s;
                    """, (canonical_id, user_id))
                
                count = cur.rowcount
                updated_slices += count
                if count > 0:
                    print(f"   Updated {count} slice_user_embeddings: {user_id} → {canonical_id}")
        
        print(f"   ✓ Updated {updated_slices} slice_user_embeddings records")
        
        # Step 6: Clean up any duplicate (slice_id, user_id) pairs that might have been created
        print("\n🧹 Step 6: Cleaning up duplicates...")
        cur.execute("""
            DELETE FROM slice_user_embeddings s1
            USING slice_user_embeddings s2
            WHERE s1.slice_user_embedding_id < s2.slice_user_embedding_id
            AND s1.slice_id = s2.slice_id
            AND s1.user_id = s2.user_id;
        """)
        duplicates_removed = cur.rowcount
        if duplicates_removed > 0:
            print(f"   ✓ Removed {duplicates_removed} duplicate records")
        else:
            print("   ✓ No duplicates found")
        
        conn.commit()
        print("\n✅ Migration complete!")
        print(f"   - Updated {updated_messages} message records")
        print(f"   - Updated {updated_slices} slice_user_embeddings records")
        if duplicates_removed > 0:
            print(f"   - Removed {duplicates_removed} duplicate records")
        
    except Exception as e:
        conn.rollback()
        print(f"\n❌ Error during migration: {e}")
        raise
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    migrate_to_canonical_ids()

