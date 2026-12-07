import os
import sqlite3
import glob
import re
import phonenumbers
from pathlib import Path
import difflib
from user_profile import USER_PROFILE
from db import get_pg_connection
from psycopg2.extras import RealDictCursor
from collections import defaultdict
import re
import phonenumbers

# === Paths to system databases ===

CHAT_DB = f"file:{Path.home() / 'Library/Messages/chat.db'}?mode=ro"
CONTACTS_GLOB = str(
    Path.home() / "Library/Application Support/AddressBook/Sources/*/AddressBook-v22.abcddb"
)

# === Postgres connection for contact_ids table ===
_pg_conn = None
_pg_cur = None

def _get_pg_cursor():
    """Get or create Postgres cursor for contact_ids operations."""
    global _pg_conn, _pg_cur
    if _pg_conn is None or _pg_conn.closed:
        _pg_conn = get_pg_connection()
        _pg_cur = _pg_conn.cursor(cursor_factory=RealDictCursor)
    return _pg_cur

# ========================================
# Normalization
# ========================================

def is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except ValueError:
        return False


def normalize_number(number: str):
    """
    Extracts and normalizes phone numbers from free-form text into E.164 format.
    Assumes US numbers if no country code is present.
    """
    normalized = set()

    candidates = re.findall(r'\+?\d[\d\-\(\)\s]{7,}\d', number)

    for raw in candidates:
        digits = re.sub(r'[^\d+]', '', raw)

        if digits.startswith('+'):
            number = digits
        else:
            number = "+1" + digits

        digit_count = len(re.sub(r'\D', '', number))
        if 10 <= digit_count <= 15:
            normalized.add(number)

    # return as one string
    return "\n".join(sorted(normalized))



def normalize_email(email: str):
    return email.strip().lower() if email else None


# ========================================
# Load Contacts (name, phones, emails)
# ========================================

def load_contacts():
    contacts = {}  # phone/email → name

    db_paths = glob.glob(CONTACTS_GLOB)
    if not db_paths:
        print("WARNING: No AddressBook db found.")
        return contacts

    for db_path in db_paths:
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
        except Exception as e:
            print("Failed to open:", db_path, e)
            continue

        # Get all contact records (name components)
        people = cur.execute("""
            SELECT Z_PK,
                   ZFIRSTNAME,
                   ZLASTNAME,
                   ZMIDDLENAME,
                   ZNICKNAME,
                   ZORGANIZATION
            FROM ZABCDRECORD;
        """).fetchall()

        # print("AAA", len(people))
        # print(people)

        # Build temporary map: id → name string
        id_to_name = {}
        for p in people:
            parts = [
                p["ZNICKNAME"],
                p["ZFIRSTNAME"],
                p["ZMIDDLENAME"],
                p["ZLASTNAME"],
                p["ZORGANIZATION"],
            ]
            name = " ".join([x for x in parts if x]).strip()
            if not name:
                name = "(No Name)"
            id_to_name[p["Z_PK"]] = name
            # print(name)

        # Phone numbers
        phones = cur.execute("""
            SELECT ZOWNER, ZFULLNUMBER
            FROM ZABCDPHONENUMBER
            WHERE ZFULLNUMBER IS NOT NULL;
        """).fetchall()

        for row in phones:
            owner = row["ZOWNER"]
            name = id_to_name.get(owner)
            norm = normalize_number(row["ZFULLNUMBER"])
            # print()
            # print(name, norm)
            if norm and name:
                contacts[norm] = name

        # Emails
        emails = cur.execute("""
            SELECT ZOWNER, ZADDRESS
            FROM ZABCDEMAILADDRESS
            WHERE ZADDRESS IS NOT NULL;
        """).fetchall()

        for row in emails:
            owner = row["ZOWNER"]
            name = id_to_name.get(owner)
            norm = normalize_email(row["ZADDRESS"])
            if norm and name:
                contacts[norm] = name

        conn.close()

    return contacts


# ========================================
# Load handle table from chat.db
# ========================================

def load_handle_table():
    conn = sqlite3.connect(CHAT_DB, uri=True)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    rows = cur.execute("""
        SELECT ROWID, id
        FROM handle;
    """).fetchall()

    conn.close()
    return rows


# ========================================
# Contact ID Mapping (Postgres)
# ========================================

def get_contact_mappings() -> dict:
    """Load existing contact name → canonical_handle_id mappings from Postgres."""
    cur = _get_pg_cursor()
    cur.execute("SELECT contact_name, canonical_handle_id FROM contact_ids;")
    rows = cur.fetchall()
    return {row["contact_name"]: row["canonical_handle_id"] for row in rows}


def ensure_contact_mapping(contact_name: str, handle_id: int):
    """Insert new contact mapping if name doesn't exist (first-wins strategy)."""
    if not contact_name or contact_name == "Unknown":
        return
    
    cur = _get_pg_cursor()
    cur.execute("""
        INSERT INTO contact_ids (contact_name, canonical_handle_id)
        VALUES (%s, %s)
        ON CONFLICT (contact_name) DO NOTHING;
    """, (contact_name, handle_id))
    _pg_conn.commit()


def print_people_and_handles():
    global lookup_cache
    if lookup_cache is None:
        lookup_cache = build_lookup()

    people = defaultdict(list)

    for handle_id, name in lookup_cache.items():
        people[name].append(handle_id)

    for name in sorted(people.keys()):
        if len(people[name]) > 1:
            handles = ", ".join(str(h) for h in sorted(people[name]))
            print(f"{name}: {handles}")


# ========================================
# Build lookup: handle_id → contact name
# ========================================

def build_lookup_from_synthetic_db():
    """
    PGDATABASE-driven bypass for synthetic/test runs: build the handle_id ->
    name lookup purely from the contact_ids table (populated directly by
    load_synthetic_data.py) instead of touching the real AddressBook/chat.db
    on disk. Without this, build_lookup() always resolves names against your
    real contacts regardless of which Postgres database is targeted, which
    silently breaks any person-focused query against synthetic data.
    """
    global canonical_lookup_cache
    cur = _get_pg_cursor()
    cur.execute("SELECT contact_name, canonical_handle_id FROM contact_ids;")
    rows = cur.fetchall()

    lookup = {0: USER_PROFILE["full_name"]}
    canonical_lookup = {}
    for row in rows:
        hid = row["canonical_handle_id"]
        lookup[hid] = row["contact_name"]
        canonical_lookup[hid] = hid

    canonical_lookup_cache = canonical_lookup
    return lookup


def build_lookup():
    if os.environ.get("PGDATABASE"):
        return build_lookup_from_synthetic_db()

    contacts = load_contacts()          # phone/email → name
    # print(contacts)
    handles = load_handle_table()       # ROWID, id (raw strings from chat.db)
    # print("AA")
    # print(len(contacts))
    # print(len(handles))

    # Load existing canonical mappings from Postgres
    contact_mappings = get_contact_mappings()  # name → canonical_handle_id
    # print(contact_mappings)

    lookup = {}
    lookup[0] = USER_PROFILE["full_name"]
    
    # Also track handle_id → canonical_handle_id mapping
    canonical_lookup = {}  # handle_id → canonical_handle_id

    for h in handles:
        hid = h["ROWID"]
        raw = h["id"]

        # match either phone or email
        norm_num = normalize_number(raw)
        norm_email = normalize_email(raw)
        # print(raw)
        # print(norm_num)

        name = None
        if norm_num and norm_num in contacts:
            name = contacts[norm_num]
        elif norm_email and norm_email in contacts:
            name = contacts[norm_email]

        # print(name)
        # print(norm_num)
        # print(norm_email)
        # print()

        contact_name = name or "Unknown"
        
        # Determine canonical handle_id for this contact
        if contact_name != "Unknown":
            if contact_name in contact_mappings:
                # Use existing canonical ID
                canonical_id = contact_mappings[contact_name]
            else:
                # First time seeing this contact - use current handle_id as canonical
                canonical_id = hid
                ensure_contact_mapping(contact_name, hid)
                # Update our local cache
                contact_mappings[contact_name] = canonical_id
        else:
            # Unknown contacts keep their own handle_id
            canonical_id = hid
        
        # Map handle_id → contact name (for lookup_contact_name)
        lookup[hid] = contact_name
        # Map handle_id → canonical_handle_id
        canonical_lookup[hid] = canonical_id

    # Store canonical_lookup in module-level cache
    global canonical_lookup_cache
    canonical_lookup_cache = canonical_lookup
    
    return lookup


# ========================================
# Public function: get name by handle_id
# ========================================

lookup_cache = None
canonical_lookup_cache = None  # handle_id → canonical_handle_id

def lookup_contact_name(handle_id: int) -> str:
    global lookup_cache
    if lookup_cache is None:
        lookup_cache = build_lookup()
    return lookup_cache.get(handle_id, "Unknown")

def contact_to_id(contact_name: str) -> int:
    if contact_name is None:
        return None
    global lookup_cache
    if lookup_cache is None:
        lookup_cache = build_lookup()
    true_contact_dict = {}
    invert_cache = {}
    last_name_included = " " in contact_name
    for key, value in lookup_cache.items():
        if value not in invert_cache or key < invert_cache[value]:
            invert_cache[value] = key
    all_people = (list)(invert_cache.keys())
    for i in range(len(all_people)):
        true_contact_name = all_people[i]
        parts = all_people[i].split(" ")
        if last_name_included:
            all_people[i] = " ".join(parts[:2])
        else:
            all_people[i] = " ".join(parts[:1])
        true_contact_dict[all_people[i]] = true_contact_name
    exact_matches = [p for p in all_people if p.lower() == contact_name.lower()]
    if exact_matches:
        matches = exact_matches[:1]
    else:
        matches = difflib.get_close_matches(contact_name, all_people, n=1)

    # print(matches)
    if matches:
        # Get the ground truth full name
        matched_full_name = true_contact_dict[matches[0]]
        # Get handle_id for the matched name
        matched_handle_id = invert_cache[matched_full_name]
        # Convert to canonical ID
        return get_canonical_handle_id(matched_handle_id)
    
    return None


def get_canonical_handle_id(handle_id: int) -> int:
    """
    Returns the canonical handle_id for a given handle_id.
    If handle_id maps to a contact name, return the canonical_id for that name.
    Otherwise return the handle_id itself.
    """
    if handle_id == 0:
        return 0  # User's own ID
    
    # Build lookup if not already done (this also builds canonical_lookup_cache)
    global lookup_cache, canonical_lookup_cache
    if lookup_cache is None:
        lookup_cache = build_lookup()
    
    # Use cached canonical lookup if available
    if canonical_lookup_cache is not None:
        return canonical_lookup_cache.get(handle_id, handle_id)
    
    # Fallback: get contact name, then look up canonical ID from Postgres
    contact_name = lookup_cache.get(handle_id, "Unknown")
    if contact_name != "Unknown":
        cur = _get_pg_cursor()
        cur.execute("""
            SELECT canonical_handle_id 
            FROM contact_ids 
            WHERE contact_name = %s;
        """, (contact_name,))
        row = cur.fetchone()
        if row:
            return row["canonical_handle_id"]
    
    # If no mapping found, return original handle_id
    return handle_id

# ========================================
# CLI
# ========================================

if __name__ == "__main__":
    print("🔍 Loading contacts + handles...")
    lookup = build_lookup()
    print(lookup)
    print("✅ Loaded mapping for", len(lookup), "handles")
    # print_people_and_handles()

    while True:
        x = input("\nEnter handle_id (or 'q'): ").strip()
        if x.lower() == "q":
            break
        if not x.isdigit():
            print("❌ Must be an integer")
            continue
        hid = int(x)
        print(f"handle_id {hid} → {lookup.get(hid, 'Unknown')}")
