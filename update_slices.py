import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import psycopg2
from psycopg2.extras import RealDictCursor
from handle_to_contact import lookup_contact_name
import embedding_backend
from datetime import timezone
from db import get_pg_connection
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from summary_length import target_and_max_output
from llm_backend import generate as llm_generate
from mention_extraction import parse_summary_and_mentions, resolve_mention_ids

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)


# ============================================================
#  SLICE CONFIGURATION
# ============================================================

SLICE_CONFIG = {
    "day": {
        "length": timedelta(days=1),
        "offsets": [
            timedelta(hours=0),    # canonical
            timedelta(hours=8),
            timedelta(hours=16)
        ]
    },
    "week": {
        "length": timedelta(days=7),
        "offsets": [
            timedelta(days=0),     # canonical
            timedelta(days=2),
            timedelta(days=5)
        ]
    },
    "month": {
        "length": "month",        # handled specially
        "offsets": [
            timedelta(weeks=0),   # canonical
            timedelta(weeks=1),
            timedelta(weeks=2),
            timedelta(weeks=3)
        ]
    }
}


# ============================================================
#  UTILITIES
# ============================================================


def get_first_ts() -> Optional[datetime]:
    pg_cur.execute("SELECT MIN(timestamp) AS ts FROM messages;")
    row = pg_cur.fetchone()
    return row["ts"] if row and row["ts"] else None


def get_slice_cutoff_ts() -> Optional[datetime]:
    """
    Floor for slice creation/finalization: slices anchored before this
    timestamp are skipped entirely, so the pipeline never walks back through
    old history that was deliberately left unsummarized. Falls back to
    get_first_ts() (true earliest message) if no cutoff has been set, which
    preserves old behavior for anyone who hasn't configured one.
    """
    pg_cur.execute("""
        SELECT value FROM system_metadata
        WHERE key = 'slice_cutoff_ts'
    """)
    row = pg_cur.fetchone()
    if row and row["value"]:
        return datetime.fromisoformat(row["value"])
    return get_first_ts()


def latest_candidate_leq(
    base: datetime,
    offsets: List[timedelta],
    step_fn,
    now_ts: datetime,
) -> Optional[datetime]:
    """
    Generate all candidates from base + offsets stepped forward,
    return the latest one <= now_ts.
    """
    candidates = []


    dt = datetime.fromisoformat("2025-12-22 00:00:00+00:00")

    candidates = []
    for off in offsets:
        curr = base + off
        if curr <= now_ts:
            candidates.append(curr)

    cnt = 0
    while cnt == 0:
        cnt = len(offsets)
        for ts in candidates[len(candidates) - len(offsets):]:
            next_cand = step_fn(ts)
            if next_cand <= now_ts:
                candidates.append(next_cand)
                cnt -= 1

    return candidates[-1]

def closest_day(now_ts: datetime) -> Optional[datetime]:
    first_ts = get_first_ts()
    if not first_ts:
        return None

    now_ts = now_ts.astimezone(timezone.utc)
    first_ts = first_ts.astimezone(timezone.utc)

    offsets = [
        timedelta(hours=0),
        timedelta(hours=8),
        timedelta(hours=16),
    ]

    return latest_candidate_leq(
        day_anchor_from(first_ts),
        offsets,
        lambda t: t + timedelta(days=1),
        now_ts,
    )

def closest_week(now_ts: datetime) -> Optional[datetime]:
    first_ts = get_first_ts()
    if not first_ts:
        return None

    now_ts = now_ts.astimezone(timezone.utc)
    offsets = [
        timedelta(days=0),
        timedelta(days=2),
        timedelta(days=5),
    ]

    return latest_candidate_leq(
        week_anchor_from(first_ts),
        offsets,
        lambda t: t + timedelta(days=7),
        now_ts,
    )

def closest_month(now_ts: datetime) -> Optional[datetime]:
    first_ts = get_first_ts()
    if not first_ts:
        return None

    now_ts = now_ts.astimezone(timezone.utc)
    first_ts = first_ts.astimezone(timezone.utc)


    offsets = [
        timedelta(weeks=0),
        timedelta(weeks=1),
        timedelta(weeks=2),
        timedelta(weeks=3),
    ]

    return latest_candidate_leq(
        month_anchor_from(first_ts),
        offsets,
        lambda t: month_add(t, 1),
        now_ts,
    )


def month_add(dt: datetime, offset_months: int) -> datetime:
    """Add months safely."""
    month = dt.month - 1 + offset_months
    year = dt.year + month // 12
    month = month % 12 + 1
    day = min(dt.day, 28)   # guarantee existence
    return dt.replace(year=year, month=month, day=day)


def month_slice_start(start: datetime) -> datetime:
    """Compute end of a month slice starting at `start`."""
    prev_month = month_add(start, -1)
    return prev_month

def month_slice_end(start: datetime) -> datetime:
    """Compute end of a month slice starting at `start`."""
    next_month = month_add(start, 1)
    return next_month


def now():
    return datetime.now().astimezone()


# ============================================================
#  SLICE CREATION
# ============================================================

def get_last_closed_conversation_end():
    pg_cur.execute("""
        SELECT MAX(end_ts) AS last_end
        FROM conversations
        WHERE end_ts IS NOT NULL;
    """)
    row = pg_cur.fetchone()
    return row["last_end"]

def latest_anchor_before(ts: datetime, base: datetime, offsets: List[timedelta]) -> datetime:
    """
    Given a base anchor and a list of offsets,
    return the latest (base + offset) that is <= ts.
    """
    candidates = [base + off for off in offsets if base + off <= ts]
    return max(candidates) if candidates else base


def day_anchor_from(ts: datetime) -> datetime:
    ts_utc = ts.astimezone(timezone.utc)

    base = ts_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    offsets = [
        timedelta(hours=0),
        timedelta(hours=8),
        timedelta(hours=16),
    ]

    return latest_anchor_before(ts_utc, base, offsets)


def week_anchor_from(ts: datetime) -> datetime:
    ts_utc = ts.astimezone(timezone.utc)

    monday = ts_utc - timedelta(days=ts_utc.weekday())
    base = monday.replace(hour=0, minute=0, second=0, microsecond=0)

    offsets = [
        timedelta(days=0),
        timedelta(days=2),
        timedelta(days=5),
    ]

    return latest_anchor_before(ts_utc, base, offsets)


def month_anchor_from(ts: datetime) -> datetime:
    ts_utc = ts.astimezone(timezone.utc)

    base = ts_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    offsets = [
        timedelta(weeks=0),
        timedelta(weeks=1),
        timedelta(weeks=2),
        timedelta(weeks=3),
    ]

    return latest_anchor_before(ts_utc, base, offsets)


def ensure_slices_up_to_last_convo():
    last_convo_end = get_last_closed_conversation_end()
    if not last_convo_end:
        return

    current_time = last_convo_end

    for slice_type, cfg in SLICE_CONFIG.items():
        offsets = cfg["offsets"]

        for offset in offsets:
            # Compute earliest possible aligned slice start -- floored at
            # the configured cutoff so slices never get created/walked for
            # history before it, instead of always starting from the true
            # earliest message in the DB.
            first_ts = get_slice_cutoff_ts()
            if not first_ts:
                return  # no slices can be created if no messages yet

            # 2. Build anchors for each slice type
            if slice_type == "day":
                anchor = day_anchor_from(first_ts)
            elif slice_type == "week":
                anchor = week_anchor_from(first_ts)
            else:  # month
                anchor = month_anchor_from(first_ts)

            start = anchor + offset
            while start <= current_time:
                # if slice_type == "month":
                #     print(start)
                end = compute_slice_end(slice_type, start)

                # Insert if not exists
                pg_cur.execute("""
                    SELECT slice_id FROM slices
                    WHERE slice_type = %s AND start_ts = %s AND end_ts = %s;
                """, (slice_type, start, end))

                if not pg_cur.fetchone():
                    pg_cur.execute("""
                        INSERT INTO slices (slice_type, start_ts, end_ts, canonical)
                        VALUES (%s, %s, %s, %s);
                    """, (
                        slice_type,
                        start,
                        end,
                        offset == timedelta(0)  # canonical only if offset=0
                    ))
                    PG_CONN.commit()

                # move one full slice forward
                start = increment_slice_start(slice_type, start)


def compute_slice_end(slice_type: str, start: datetime) -> datetime:
    if SLICE_CONFIG[slice_type]["length"] == "month":
        return month_slice_end(start)
    else:
        return start + SLICE_CONFIG[slice_type]["length"]


def increment_slice_start(slice_type: str, start: datetime) -> datetime:
    """Move start forward by exactly one full slice length."""
    if SLICE_CONFIG[slice_type]["length"] == "month":
        return month_add(start, 1)
    else:
        return start + SLICE_CONFIG[slice_type]["length"]


# ============================================================
#  SLICE COMPLETION CHECKER
# ============================================================

def get_unfinished_slices() -> List[dict]:
    """
    Return slices whose end_ts < now and NOT YET finalized, floored at
    the configured cutoff so old backlog from before it (e.g. historical
    slices nobody asked to finalize) is left alone rather than finalized on
    every pipeline tick.

    Keyed on the `finalized` flag, NOT "summary_text IS NULL" -- a slice's
    summary_text is deliberately cleared (while finalized stays TRUE) once
    it's been consumed by its parent and the context-expansion ladder no
    longer needs it (see delete_consumed_summary_text()). Using
    summary_text as the "done" signal would make an already-finalized,
    text-cleared slice look unfinished again and get wastefully/incorrectly
    re-finalized on every subsequent check_slice_ends() pass.
    """
    cutoff = get_slice_cutoff_ts()
    pg_cur.execute("""
        SELECT *
        FROM slices
        WHERE end_ts <= NOW()
          AND finalized = FALSE
          AND (%s IS NULL OR start_ts >= %s)
        ORDER BY start_ts ASC;
    """, (cutoff, cutoff))
    return list(pg_cur.fetchall())


def check_slice_ends():
    """Find slices that ended and finalize them in correct order."""
    slices = get_unfinished_slices()

    if not slices:
        return

    # Process in type order: day → week → month
    order = {"day": 1, "week": 2, "month": 3}
    slices.sort(key=lambda s: (order[s["slice_type"]], s["start_ts"]))

    for slice_row in slices:
        finalize_slice(slice_row)


# ============================================================
#  LOWER-SUMMARY RETRIEVAL (UNIFIED FUNCTION)
# ============================================================

def get_all_lower_slice_ids(slice_row: dict) -> List[int]:
    slice_type = slice_row["slice_type"]
    start, end = slice_row["start_ts"], slice_row["end_ts"]

    if slice_type == "month":
        lower_type = "week"
    elif slice_type == "week":
        lower_type = "day"
    else:
        return []  # day has no children

    pg_cur.execute("""
        SELECT slice_id
        FROM slices
        WHERE slice_type = %s
          AND start_ts >= %s
          AND end_ts <= %s;
    """, (lower_type, start, end))

    return [r["slice_id"] for r in pg_cur.fetchall()]



def get_lower_summaries(slice_row: dict) -> List[str]:
    """Get summaries from the lower layer (day→convo, week→day, month→week)."""

    type_ = slice_row["slice_type"]
    start = slice_row["start_ts"]
    end = slice_row["end_ts"]
    slice_id = slice_row["slice_id"]

    if type_ == "day":
        # Pull conversation summaries
        pg_cur.execute("""
            SELECT summary_text
            FROM conversations
            WHERE summary_text IS NOT NULL
              AND start_ts >= %s
              AND end_ts <= %s
            ORDER BY start_ts ASC;
        """, (start, end))

    else:
        # week ← day   OR   month ← week
        lower_type = "day" if type_ == "week" else "week"
        pg_cur.execute("""
            SELECT summary_text
            FROM slices
            WHERE slice_type = %s
              AND canonical = TRUE
              AND summary_text IS NOT NULL
              AND start_ts >= %s
              AND end_ts <= %s
            ORDER BY start_ts ASC;
        """, (lower_type, start, end))

    rows = pg_cur.fetchall()
    return [r["summary_text"] for r in rows if r["summary_text"]]


def get_lower_mentioned_ids(slice_row: dict) -> set:
    """
    Union of mentioned_user_ids from the lower layer (day<-conversation,
    week<-day, month<-week). Re-extracting mentions from the global summary
    text alone loses mentions that got compressed out of the rollup (e.g. a
    one-off mention in a single conversation can vanish from a day's summary
    even though it's still correctly stored on that conversation) -- pulling
    the ids directly from the children guarantees a mention tagged at any
    lower level survives at least one level up, regardless of what the
    summarization LLM chose to keep in the prose.
    """
    type_ = slice_row["slice_type"]
    start = slice_row["start_ts"]
    end = slice_row["end_ts"]

    if type_ == "day":
        pg_cur.execute("""
            SELECT mentioned_user_ids
            FROM conversations
            WHERE summary_text IS NOT NULL
              AND start_ts >= %s
              AND end_ts <= %s;
        """, (start, end))
    else:
        lower_type = "day" if type_ == "week" else "week"
        pg_cur.execute("""
            SELECT mentioned_user_ids
            FROM slices
            WHERE slice_type = %s
              AND canonical = TRUE
              AND summary_text IS NOT NULL
              AND start_ts >= %s
              AND end_ts <= %s;
        """, (lower_type, start, end))

    rows = pg_cur.fetchall()
    ids = set()
    for r in rows:
        if r["mentioned_user_ids"]:
            ids.update(int(uid) for uid in r["mentioned_user_ids"])
    return ids


# ============================================================
#  USER-LEVEL SUMMARIES
# ============================================================

def get_user_summaries(slice_row: dict) -> Dict[str, List[str]]:
    """
    Unified and hierarchical:
    - day slices pull user summaries from conversations/messages
    - week slices aggregate from canonical day slices
    - month slices aggregate from canonical week slices
    """

    type_ = slice_row["slice_type"]
    start, end = slice_row["start_ts"], slice_row["end_ts"]

    # -------------------------
    # DAY LEVEL — base layer
    # -------------------------
    if type_ == "day":
        pg_cur.execute("""
            SELECT DISTINCT m.sender_id, c.conversation_id, c.summary_text, c.start_ts
            FROM conversations c
            JOIN messages m ON m.conversation_id = c.conversation_id
            WHERE c.summary_text IS NOT NULL
              AND c.start_ts >= %s
              AND c.end_ts <= %s
              AND m.sender_id != 0
            ORDER BY c.start_ts ASC;
        """, (start, end))

        rows = pg_cur.fetchall()
        user_map: Dict[str, List[str]] = {}

        for r in rows:
            if not r["summary_text"]:
                continue
            uid = str(r["sender_id"])
            user_map.setdefault(uid, []).append(r["summary_text"])

        return user_map

    # -------------------------
    # WEEK or MONTH — aggregate from lower slices
    # -------------------------
    lower_type = "day" if type_ == "week" else "week"

    pg_cur.execute("""
            SELECT slice_id
            FROM slices
            WHERE slice_type = %s
            AND canonical = TRUE
            AND start_ts >= %s
            AND end_ts <= %s
            ORDER BY start_ts ASC;
        """, (lower_type, start, end))

    lower_slice_ids = [row["slice_id"] for row in pg_cur.fetchall()]

    if not lower_slice_ids:
        return {}

    # 2. Fetch per-user summaries for these slices from slice_user_embeddings
    pg_cur.execute("""
        SELECT slice_id, user_id, summary_text
        FROM slice_user_embeddings
        WHERE slice_id = ANY(%s)
          AND user_id != 0
        ORDER BY slice_id ASC, created_at ASC;
    """, (lower_slice_ids,))

    rows = pg_cur.fetchall()

    user_map: Dict[int, List[str]] = {}

    for r in rows:
        if not r["summary_text"]:
            continue

        uid = r["user_id"]
        user_map.setdefault(uid, []).append(r["summary_text"])

    return user_map



# ============================================================
#  OPENAI SUMMARIZATION + EMBEDDINGS
# ============================================================

def build_global_summary_prompt(summaries: List[str], slice_type: str, target_tokens: int) -> str:
    joined = "\n\n".join(summaries)

    # Vary instruction based on slice type
    if slice_type == "day":
        target = "a single day"
    elif slice_type == "week":
        target = "an entire week"
    else:
        target = "an entire month"

    return (
        f"You are writing a cross-chat, cross-group summary for {target}.\n"
        f"This summary spans many both related and unrelated group chats and personal conversations.\n"
        f"It should read like a narrative overview, not a list.\n\n"

        "Instructions:\n"
        "- Write in flowing prose, fragments or incomplete phrases are fine.\n"
        "- DO NOT use bullet points.\n"
        "- Focus on the most important events, decisions, plans, emotional moments, and patterns.\n"
        "- Abstract away noise and combine related events.\n"
        "- If some conversations are trivial or repetitive, compress or skip them.\n"
        f"- Aim for roughly {target_tokens} tokens. Do not pad the summary to reach this length "
        "if there is not enough substantive content -- a short period with little happening should "
        "get a short summary.\n"
        "- Also identify any people referred to across these summaries who are notable enough "
        "to carry into this overview (ignore one-off trivial mentions that don't fit the narrative).\n\n"

        "Return STRICT JSON ONLY in this exact format:\n"
        '{"summary": "...", "mentions": ["Name1", "Name2"]}\n'
        "Rules for the JSON:\n"
        "- If no one notable is mentioned, use an empty list: \"mentions\": []\n"
        "- Use double quotes, no trailing commas, no extra keys, no prose outside the JSON.\n\n"

        "Here are the source summaries, in chronological order:\n\n"
        f"{joined}\n\n"
        "Final Narrative Summary (as JSON):"
    )



def build_user_summary_prompt(user_name: str, summaries: List[str], target_tokens: int) -> str:
    joined = "\n\n".join(summaries)
    return (
        f"You are producing a personal summary for the user '{user_name}'.\n\n"
        "These summaries originate from different slices (day/week/month) but all "
        "represent conversations that this specific user participated in.\n\n"
        "TASK:\n"
        "- Produce a clean, readable aggregation of the user’s personal interactions.\n"
        "- Focus ONLY on what this user said, received, decided, asked, or planned.\n"
        "- Maintain strict accuracy and do not infer external context.\n"
        f"- Aim for roughly {target_tokens} tokens -- fragments are fine, do not pad the summary "
        "if this person had little activity in this window.\n\n"
        "Here are the relevant summaries in chronological order:\n\n"
        f"{joined}\n\n"
        "Final Personal Summary:"
    )


def summarize_text(text: str, max_output_tokens: int = 500) -> str:
    resp = llm_generate(text, max_output_tokens=max_output_tokens)
    return resp.output_text.strip()


def summarize_text_with_mentions(text: str, max_output_tokens: int = 500):
    """Like summarize_text, but for prompts (global slice summaries) that
    also ask for a mentions list. Returns (summary_text, mention_names)."""
    resp = llm_generate(text, max_output_tokens=max_output_tokens)
    raw = resp.output_text.strip()
    summary, mentions = parse_summary_and_mentions(raw)
    if summary is None:
        summary = raw
        mentions = []
    return summary.strip(), mentions


def embed_text(text: str) -> List[float]:
    return embedding_backend.embed_document(text)


# ============================================================
#  FINALIZING A SLICE
# ============================================================

def update_slice_hierarchy_from_geometry(slice_row: dict):
    slice_id = slice_row["slice_id"]

    child_ids = get_all_lower_slice_ids(slice_row)
    if not child_ids:
        return

    pg_cur.execute("""
        UPDATE slices
        SET child_slice_ids = %s
        WHERE slice_id = %s;
    """, (child_ids, slice_id))

    for cid in child_ids:
        pg_cur.execute("""
            UPDATE slices
            SET parent_slice_ids = (
                SELECT ARRAY(
                    SELECT DISTINCT UNNEST(parent_slice_ids || %s)
                )
            )
            WHERE slice_id = %s;
        """, ([slice_id], cid))


def delete_consumed_summary_text(child_ids: List[int]):
    """
    Clears summary_text (global AND per-user) for slices that have just
    been consumed by a parent's finalize_slice() -- summary_embedding is
    left untouched since routing's beam search scores purely on embeddings
    (route_query.score_item() never reads summary_text for scoring, only
    carries it along for display).

    Safe because, with the context-expansion ladder removed (see
    route_query.answer_query()'s docstring), a canonical slice's
    summary_text has exactly ONE reader: the one-time aggregation step
    that just ran to build its parent (get_lower_summaries() /
    get_user_summaries(), both filtered to canonical=TRUE lower slices).
    Once that parent is finalized, the child's text has no remaining
    reader at all -- only its embedding is ever touched again.

    Conversation-level summary_text is NEVER touched here -- it's the one
    layer still read directly by the final answer step
    (route_query.query_with_conversations()), so it's not "consumed" the
    same way a slice's text is.
    """
    if not child_ids:
        return

    pg_cur.execute("""
        UPDATE slices
        SET summary_text = NULL
        WHERE slice_id = ANY(%s);
    """, (child_ids,))

    pg_cur.execute("""
        UPDATE slice_user_embeddings
        SET summary_text = NULL
        WHERE slice_id = ANY(%s);
    """, (child_ids,))


def delete_non_canonical_summary_text():
    """
    Non-canonical (offset) slices are built purely for query-time temporal
    alignment and are never read by aggregation (get_lower_summaries() /
    get_user_summaries() both filter to canonical=TRUE) -- with the
    context-expansion ladder removed, their summary_text has no reader at
    all, ever. Safe to clear unconditionally, independent of parent
    finalization timing.
    """
    pg_cur.execute("""
        UPDATE slices
        SET summary_text = NULL
        WHERE canonical = FALSE
          AND summary_text IS NOT NULL;
    """)

    pg_cur.execute("""
        UPDATE slice_user_embeddings
        SET summary_text = NULL
        WHERE slice_id IN (SELECT slice_id FROM slices WHERE canonical = FALSE)
          AND summary_text IS NOT NULL;
    """)


def finalize_slice(slice_row: dict):
    slice_id = slice_row["slice_id"]
    slice_type = slice_row["slice_type"]
    start_ts = slice_row["start_ts"]
    end_ts = slice_row["end_ts"]

    print(f"Finalizing slice {slice_id} ({slice_type})")

    # ----------------------------------------------------
    # GLOBAL SUMMARY
    # ----------------------------------------------------
    lower_summaries = get_lower_summaries(slice_row)
    if lower_summaries:
        joined_lower = "\n\n".join(lower_summaries)
        target_tokens, max_output_tokens = target_and_max_output(joined_lower, f"slice_{slice_type}")
        global_prompt = build_global_summary_prompt(lower_summaries, slice_type, target_tokens)
        global_summary, mention_names = summarize_text_with_mentions(global_prompt, max_output_tokens=max_output_tokens)
        global_embedding = embed_text(global_summary)
    else:
        global_summary = None
        global_embedding = None
        mention_names = []

    # ----------------------------------------------------
    # PER-USER SUMMARIES
    # (canonical slices only -- non-canonical offset slices exist purely for
    # query-time temporal alignment and would otherwise re-summarize the same
    # per-person activity up to 3-4x redundantly)
    # ----------------------------------------------------
    user_summaries = {}
    active_user_ids = set()

    if slice_row["canonical"]:
        user_map = get_user_summaries(slice_row)
        active_user_ids = {int(uid) for uid in user_map.keys()}

        for user_id, summary_list in user_map.items():
            username = lookup_contact_name(int(user_id)) or f"User {user_id}"
            joined_user_input = "\n\n".join(summary_list)
            target_tokens, max_output_tokens = target_and_max_output(
                joined_user_input, f"peruser_{slice_type}"
            )
            user_prompt = build_user_summary_prompt(username, summary_list, target_tokens)
            user_summary = summarize_text(user_prompt, max_output_tokens=max_output_tokens)
            user_embedding = embed_text(user_summary)

            user_summaries[user_id] = user_summary

            # STORE IN slice_user_embeddings
            pg_cur.execute("""
                INSERT INTO slice_user_embeddings (
                    slice_id,
                    user_id,
                    summary_text,
                    summary_embedding
                )
                VALUES (%s, %s, %s, %s);
            """, (
                slice_id,
                int(user_id),
                user_summary,
                user_embedding
            ))

    # ----------------------------------------------------
    # UPDATE slices TABLE
    # ----------------------------------------------------
    mentioned_ids = resolve_mention_ids(mention_names, exclude_ids=active_user_ids)
    # NOTE: do NOT subtract active_user_ids from get_lower_mentioned_ids() here --
    # someone can be both actively chatting AND separately mentioned (about something
    # unrelated) in the same slice. Subtracting dropped real mentions whenever the
    # mentioned person also happened to have their own activity that day/week/month.
    mentioned_ids = sorted(set(mentioned_ids) | get_lower_mentioned_ids(slice_row))

    pg_cur.execute("""
        UPDATE slices
        SET summary_text = %s,
            summary_embedding = %s,
            mentioned_user_ids = %s,
            finalized = TRUE
        WHERE slice_id = %s;
    """, (global_summary, global_embedding, mentioned_ids, slice_id))

    update_slice_hierarchy_from_geometry(slice_row)

    # This slice's own summary (global_summary / mentioned_ids) just got
    # built FROM its children's summary_text -- that text has now been
    # consumed and has no remaining reader, so it's safe to clear.
    child_ids = get_all_lower_slice_ids(slice_row)
    delete_consumed_summary_text(child_ids)

    PG_CONN.commit()

    print(f"Slice {slice_id} finalized.\n\n")


# ============================================================
#  MAIN LOOP
# ============================================================

def update_slices_once():
    ensure_slices_up_to_last_convo()
    check_slice_ends()
    delete_non_canonical_summary_text()
    PG_CONN.commit()

def update_slices_loop():
    while True:
        ensure_slices_up_to_last_convo()
        check_slice_ends()
        delete_non_canonical_summary_text()
        PG_CONN.commit()
        time.sleep(300)  # run every 5 minutes


if __name__ == "__main__":
    update_slices_loop()
