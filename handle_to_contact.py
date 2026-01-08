import sqlite3
import glob
import re
import phonenumbers
from pathlib import Path
import difflib
from user_profile import USER_PROFILE
from collections import defaultdict

# === Paths to system databases ===

CHAT_DB = f"file:{Path.home() / 'Library/Messages/chat.db'}?mode=ro"
CONTACTS_GLOB = str(
    Path.home() / "Library/Application Support/AddressBook/Sources/*/AddressBook-v22.abcddb"
)

# ========================================
# Normalization
# ========================================

def normalize_number(number: str):
    """Convert phone number → E.164 format if valid."""
    if not number:
        return None
    cleaned = re.sub(r"[^\d+]", "", number)
    try:
        parsed = phonenumbers.parse(cleaned, "US")
        if phonenumbers.is_valid_number(parsed):
            return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
    except:
        pass
    return None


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

def build_lookup():
    contacts = load_contacts()          # phone/email → name
    handles = load_handle_table()       # ROWID, id (raw strings from chat.db)

    lookup = {}
    lookup[0] = USER_PROFILE["full_name"]


    for h in handles:
        hid = h["ROWID"]
        raw = h["id"]

        # match either phone or email
        norm_num = normalize_number(raw)
        norm_email = normalize_email(raw)

        name = None
        if norm_num and norm_num in contacts:
            name = contacts[norm_num]
        elif norm_email and norm_email in contacts:
            name = contacts[norm_email]

        lookup[hid] = name or "Unknown"

    return lookup


# ========================================
# Public function: get name by handle_id
# ========================================

lookup_cache = None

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
    matches = difflib.get_close_matches(contact_name, all_people, n=1)
    return invert_cache[true_contact_dict[matches[0]]] if matches else None

# ========================================
# CLI
# ========================================

if __name__ == "__main__":
    print("🔍 Loading contacts + handles...")
    lookup = build_lookup()
    print("✅ Loaded mapping for", len(lookup), "handles")
    print_people_and_handles()

    while True:
        x = input("\nEnter handle_id (or 'q'): ").strip()
        if x.lower() == "q":
            break
        if not x.isdigit():
            print("❌ Must be an integer")
            continue
        hid = int(x)
        print(f"handle_id {hid} → {lookup.get(hid, 'Unknown')}")
