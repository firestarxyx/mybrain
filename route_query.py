import os
import re
import time
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime
import numpy as np
from handle_to_contact import lookup_contact_name
from handle_to_contact import contact_to_id
import json
from update_slices import month_add, closest_day, closest_week, closest_month, month_slice_start
from datetime import timedelta
from user_profile import USER_PROFILE
from db import get_pg_connection
from typing import Optional
from dataclasses import dataclass
from typing import List
from llm_backend import generate as llm_generate
import embedding_backend


PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)

# Testing toggle for the mentions/references feature -- lets routing be
# A/B'd with mentions on vs. off against the same stored data, since
# mentioned_user_ids is still populated either way regardless of this flag.
MENTIONS_ENABLED = os.environ.get("MENTIONS_ENABLED", "true").lower() != "false"


# ============================================================
# UTILITIES
# ============================================================

# SCOPE_JUDGE_SYSTEM_PROMPT = """
# You are an evaluation assistant for a memory-based question answering system.

# Your task is to decide whether the system should EXPAND CONTEXT
# (e.g. include broader temporal summaries like week or month).

# You are given:
# - the user's question
# - the model's answer
# - the current_context_scope:
#     one of ["conversation", "day", "week", "month"]
# - the proposed_context_scope:
#     one of ["day", "week", "month"]

# The proposed_context_scope is always broader than the current_context_scope
# (e.g. conversation -> day, day -> week, week -> month).

# You must evaluate ONLY:
# 1) inadequacy:
#    - true if the answer is vague, hedged, generic, incomplete,
#      or clearly fails to address the question as asked
#    - false if the answer is specific and directly responsive
#    - judge inadequacy relative to the current_context_scope only

# 2) needs_broader_context:
#    - true if the QUESTION inherently benefits from a broader temporal scope
#      than the current_context_scope, and would reasonably be better answered
#      using the proposed_context_scope
#    - examples include questions involving:
#        * superlatives (e.g. happiest, most important)
#        * reflection or evaluation over time
#        * trends, patterns, or change
#        * overall or comparative judgments
#    - false if the question can be answered from the current_context_scope alone

# 3) result:
#    - true if (inadequacy == true OR needs_broader_context == true)
#    - false otherwise

# IMPORTANT RULES:
# - Do NOT judge factual correctness.
# - Do NOT assume access to conversations or evidence beyond the scopes given.
# - Do NOT rewrite or improve the answer.
# - Be conservative: if the proposed_context_scope would meaningfully improve
#   the answer quality, mark needs_broader_context = true.
# - result should logically be true only if inadequacy OR needs_broader_context is true.

# Return STRICT JSON ONLY with this exact format:
# {
#   "result": true or false,
#   "inadequacy": true or false,
#   "needs_broader_context": true or false
# }

# Use lowercase true/false.
# Do not include extra keys.
# Do not include explanations.
# """

INADEQUACY_JUDGE_SYSTEM_PROMPT = """
You are an evaluation assistant for a memory-based question answering system.

Your task is to decide whether the model's ANSWER is INADEQUATE
given the user's question and the current context scope.

You are given:
- the user's question
- the model's answer
- the current_context_scope:
    one of ["conversation", "day", "week", "month"]

You must evaluate ONLY:

1) inadequacy:
   - true if the answer is vague, hedged, generic, incomplete,
     evasive, or clearly fails to address the question as asked
   - false if the answer is specific and directly responsive
   - judge adequacy ONLY relative to the current_context_scope
     (do NOT penalize the answer for missing broader context)

IMPORTANT RULES:
- Do NOT judge factual correctness.
- Do NOT assume access to information beyond the current_context_scope.
- Do NOT rewrite, improve, or suggest alternatives.
- Do NOT consider whether broader context *could* help;
  only judge whether the answer is adequate as-is.

Return STRICT JSON ONLY with this exact format:
{
  "inadequacy": true or false
}

Use lowercase true/false.
Do not include extra keys.
Do not include explanations.
"""

NEEDS_BROADER_CONTEXT_SYSTEM_PROMPT = """
You are an evaluation assistant for a memory-based question answering system.

Your task is to decide whether answering the user's QUESTION
would inherently benefit from expanding the available context.

Context expansion may include:
- broader temporal scope (e.g. conversation → day → week → month)
- aggregation of more memory beyond the current context slice

You are given:
- the user's question
- the current_context_scope:
    one of ["conversation", "day", "week", "month"]
- the proposed_context_scope:
    one of ["day", "week", "month"]

The proposed_context_scope is always broader than the current_context_scope
(e.g. conversation → day, day → week, week → month).

You must evaluate ONLY:

1) needs_broader_context:
   - true if the QUESTION would reasonably be better answered
     by expanding to the proposed_context_scope, because it:
       * requires aggregation of more information than a single
         current_context_scope slice is likely to contain, OR
       * involves reflection, evaluation, trends, or change over time, OR
       * involves superlatives or comparative judgments, OR
       * explicitly or implicitly asks for exhaustive, holistic,
         or "everything you know" information about a person,
         topic, or entity (e.g. "tell me all about X")
   - false if the question can be adequately answered
     from the current_context_scope alone

IMPORTANT RULES:
- Do NOT consider or infer any model answer.
- Do NOT judge answer quality or completeness.
- Do NOT assume access to conversations or evidence beyond the scopes given.
- Be conservative: mark needs_broader_context = true ONLY if expanding
  to the proposed_context_scope would meaningfully improve the answer.

Return STRICT JSON ONLY with this exact format:
{
  "needs_broader_context": true or false
}

Use lowercase true/false.
Do not include extra keys.
Do not include explanations.
"""



@dataclass
class RouteNode:
    slice: dict
    score: float
    parent: Optional["RouteNode"]

    def __eq__(self, other):
        if not isinstance(other, RouteNode):
            return NotImplemented
        return self.slice["slice_id"] == other.slice["slice_id"]

    def __hash__(self):
        return hash(self.slice["slice_id"])


def to_float_vector(v):
    # Handle pgvector string "(..)" or "[..]"
    if isinstance(v, str):
        v = v.replace("(", "").replace(")", "")
        v = v.replace("[", "").replace("]", "")
        v = [float(x) for x in v.split(",") if x.strip()]
        return np.array(v, dtype=float)

    # Handle Decimal or mixed lists
    return np.array([float(x) for x in v], dtype=float)


def cosine(a, b):
    a = np.array(a)
    b = np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embed_query(q: str):
    return embedding_backend.embed_query(q)


def resolve_slice_from_time(unit: str, offsets: List[int], now_dt: datetime):
    if unit == "none":
        return None

    slices = []

    for offset in offsets:
        if unit == "day":
            end = closest_day(now_dt) + timedelta(days=offset)
            start = end - timedelta(days=1)

        elif unit == "week":
            end = closest_week(now_dt) + timedelta(weeks=offset)
            start = end - timedelta(weeks=1)

        elif unit == "month":
            end = month_add(closest_month(now_dt), offset)
            start = month_slice_start(end)
            # print(closest_month(now_dt))

        else:
            continue

        slices.append({
            "start_ts": start,
            "end_ts": end,
        })

    if not slices:
        raise ValueError(f"No slices found for given time")

    slices.sort(key=lambda s: s["end_ts"], reverse=True)

    # print(unit, slices)

    return {
        "slice_type": unit,
        "slices": slices
    }

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _day_window(d) -> dict:
    """
    A single calendar date -> its midnight-to-midnight UTC day window.
    Real day slices are anchored at one of 3 offsets (0h/8h/16h past a
    corpus-specific anchor, see update_slices.closest_day) rather than
    plain UTC midnight, so this won't always hit an exact slice match --
    but fetch_slices' existing nearest-slice fallback (tolerance=1 day,
    see SLICE_FALLBACK_TOLERANCE) covers that gap already.
    """
    from datetime import timezone as _tz
    start = datetime(d.year, d.month, d.day, tzinfo=_tz.utc)
    return {"start_ts": start, "end_ts": start + timedelta(days=1)}


def _parse_single_date(text: str, now_dt: datetime):
    """
    Parses one absolute date from text, trying ISO (YYYY-MM-DD) first, then
    a natural "<month> <day>[, <year>]" form (e.g. "march 2", "march 2 2026",
    "nov 10, 2026"). Year defaults to now_dt's year if omitted. Returns a
    datetime.date or None if nothing matched.
    """
    t = text.strip().lower()

    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return datetime(y, mo, d).date()
        except ValueError:
            return None

    month_names = "|".join(_MONTHS.keys())
    m = re.fullmatch(rf"({month_names})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?", t)
    if m:
        mo = _MONTHS[m.group(1)]
        d = int(m.group(2))
        y = int(m.group(3)) if m.group(3) else now_dt.year
        try:
            return datetime(y, mo, d).date()
        except ValueError:
            return None

    return None


def resolve_exact_date_hint(text: str, now_dt: datetime) -> Optional[dict]:
    """
    Deterministic resolution for EXACT date and date-range hints, tried
    before resolve_time_template/llm_time_resolver's relative-offset logic.
    Returns a fully-formed {"slice_type": "day", "slices": [...]} dict
    (the same shape resolve_slice_from_time produces) or None if the text
    isn't an exact date/range, so the caller falls back to relative parsing.

    Supported forms:
      - ISO single date:  "2026-11-10"
      - ISO range:         "2026-11-01 to 2026-11-08" (also "through"/"until")
      - Natural single:    "march 2", "march 2nd", "march 2, 2026", "nov 10 2026"
      - Natural range:     "march 2 to march 9", "nov 1 to nov 8 2026"

    A range is resolved to one day-level window per calendar day in the
    range (inclusive), matching how "last N days" already produces a list
    of day slices -- so no downstream code needs to change. Note: "-" is
    NOT accepted as a bare range delimiter (only "to"/"through"/"until"
    are) since it collides with the "-" inside ISO dates themselves.
    """
    t = text.strip().lower()

    range_m = re.fullmatch(r"(.+?)\s*(?:to|through|until)\s*(.+)", t)
    if range_m:
        start_date = _parse_single_date(range_m.group(1), now_dt)
        end_date = _parse_single_date(range_m.group(2), now_dt)
        if start_date is not None and end_date is not None:
            if end_date < start_date:
                start_date, end_date = end_date, start_date
            slices = []
            d = start_date
            while d <= end_date:
                slices.append(_day_window(d))
                d += timedelta(days=1)
            return {"slice_type": "day", "slices": slices}
        return None

    single_date = _parse_single_date(t, now_dt)
    if single_date is not None:
        return {"slice_type": "day", "slices": [_day_window(single_date)]}

    return None


def resolve_time_template(text: str, now_dt: datetime) -> Optional[dict]:
    """
    Deterministic resolution for common, unambiguous relative-time phrasings
    (today/yesterday, this/last week/month, "N days/weeks/months ago",
    "last N days/weeks/months", "last <weekday>"). Returns None if the text
    doesn't match a known template, so the caller can fall back to the LLM
    for anything genuinely ambiguous or open-ended.

    Offset semantics match llm_time_resolver's contract exactly: offset=0 is
    the period containing `now`, offset=-N is N periods before that.
    """
    t = text.strip().lower()
    # normalize "a/an X ago" -> "1 X ago"
    t = re.sub(r"\b(a|an)\s+(day|week|month)\b", r"1 \2", t)

    if t in ("today",):
        return {"unit": "day", "offsets": [0]}
    if t in ("yesterday",):
        return {"unit": "day", "offsets": [-1]}
    if t in ("this week", "earlier this week"):
        return {"unit": "week", "offsets": [0]}
    if t in ("last week",):
        return {"unit": "week", "offsets": [-1]}
    if t in ("this month",):
        return {"unit": "month", "offsets": [0]}
    if t in ("last month",):
        return {"unit": "month", "offsets": [-1]}

    m = re.fullmatch(r"(\d+)\s+days?\s+ago", t)
    if m:
        return {"unit": "day", "offsets": [-int(m.group(1))]}

    m = re.fullmatch(r"(\d+)\s+weeks?\s+ago", t)
    if m:
        return {"unit": "week", "offsets": [-int(m.group(1))]}

    m = re.fullmatch(r"(\d+)\s+months?\s+ago", t)
    if m:
        return {"unit": "month", "offsets": [-int(m.group(1))]}

    m = re.fullmatch(r"last\s+(\d+)\s+days?", t)
    if m:
        n = int(m.group(1))
        return {"unit": "day", "offsets": list(range(-n, 0))}

    m = re.fullmatch(r"last\s+(\d+)\s+weeks?", t)
    if m:
        n = int(m.group(1))
        return {"unit": "week", "offsets": list(range(-n, 0))}

    m = re.fullmatch(r"last\s+(\d+)\s+months?", t)
    if m:
        n = int(m.group(1))
        return {"unit": "month", "offsets": list(range(-n, 0))}

    m = re.fullmatch(r"last\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", t)
    if m:
        target_weekday = _WEEKDAYS[m.group(1)]
        days_back = (now_dt.weekday() - target_weekday) % 7
        if days_back == 0:
            days_back = 7  # "last Monday" on a Monday means the prior one, not today
        return {"unit": "day", "offsets": [-days_back]}

    return None


def llm_time_resolver(query: str, now_dt: datetime) -> dict:
    template_result = resolve_time_template(query, now_dt)
    if template_result is not None:
        print(f"[template match] {query!r} -> {template_result}")
        return template_result

    now_context = (
        "Current time context:\n"
        f"- Timestamp: {now_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
        f"- Day of week: {now_dt.strftime('%A')}\n"
        f"- ISO date: {now_dt.date().isoformat()}\n"
        "- Weeks start on Monday.\n"
    )

    system_prompt = (
        "You are a temporal reasoning assistant.\n\n"
        f"{now_context}\n"
        "Given a user query, determine if it refers to a specific time period.\n\n"
        "Return STRICT JSON with:\n"
        "- unit: one of [day, week, month, none]\n"
        "- offsets: an array of integers relative to the CURRENT period\n"
        "  (0=current, -1=previous, -2=two ago, etc)\n\n"
        "Rules:\n"
        "- If no time reference exists, return unit=none and offsets=[0].\n"
        "- Always return EXACT integers, never ranges or strings.\n"
        "- For phrases like 'last N days/weeks/months', expand explicitly.\n"
        "- For example, 'last 3 days' → offsets [-3, -2, -1].\n"
        "- Resolve phrases like 'on Thursday' to the MOST RECENT matching day.\n"
        "- If ambiguous, prefer fewer offsets rather than guessing.\n"
        "- Output JSON ONLY. No prose, no markdown.\n\n"
        "Examples:\n"
        "- 'yesterday' → {\"unit\":\"day\",\"offsets\":[-1]}\n"
        "- 'last 3 days' → {\"unit\":\"day\",\"offsets\":[-3,-2,-1]}\n"
        "- 'earlier this week' → {\"unit\":\"week\",\"offsets\":[0]}\n"
        "- 'last 2 weeks' → {\"unit\":\"week\",\"offsets\":[-2,-1]}\n"
        "- 'last month' → {\"unit\":\"month\",\"offsets\":[-1]}\n"
        "- 'what have I been doing?' → {\"unit\":\"none\",\"offsets\":[0]}\n"
    )

    resp = llm_generate(
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        max_output_tokens=120,
    )

    raw = resp.output_text.strip()

    try:
        data = json.loads(raw)
    except Exception as e:
        print("Time resolver JSON error:", e)
        print(raw)
        return {"unit": "none", "offsets": [0]}

    # -------------------------
    # Hard safety clamps
    # -------------------------
    if data.get("unit") not in ("day", "week", "month", "none"):
        data["unit"] = "none"

    offsets = data.get("offsets")
    if not isinstance(offsets, list) or not all(isinstance(o, int) for o in offsets):
        data["offsets"] = [0]

    # De-duplicate + sort (oldest → newest)
    data["offsets"] = sorted(set(data["offsets"]))

    print(data)
    return data



def llm_route_filters(query: str):
    """
    Extracts:
      - refined query
      - likely time target from the query
      - whether to prefer user summaries
      - which user (if any)
    """
    system_prompt = (
        "You are a classifier that extracts routing metadata for a memory retrieval system.\n"
        "Determine:\n"
        "1. clean_query (string)\n"
        "- A normalized version of the query suitable for semantic search and embedding.\n"
        "- Remove politeness, filler, and meta phrases (e.g. 'can you remind me', "
        "'I was wondering').\n"
        "- Preserve the original meaning and intent.\n"
        "- Do NOT paraphrase or infer new meaning.\n\n"
        "Example:\n"
        "  Input:  'Can you remind me what I said to John about moving?'\n"
        "  Output: 'what I said to John about moving'\n\n"

        "2. A `user_focus`: true/false (keep lowercase).\n"
        "   true if the answer to the query would be found in interactions with a specific person.\n"
        "   Any query that names a specific person is about that person -- this includes "
        "questions about an event or achievement happening TO them (a promotion, an award, "
        "a new job, an injury, a breakup, etc.), not just direct conversations with them.\n"
        "   Example: 'Did Jordan get a promotion?' -> user_focus=true, target_user='Jordan' "
        "(the word 'promotion' does not make this a general-topic query -- it is still "
        "specifically about Jordan).\n"
        "\n"
        "3. A `target_user`: the person's name if applicable, otherwise null.\n"
        "Return STRICT JSON ONLY in the format:\n"
        "{\"clean_query\":\"...\",\"user_focus\":true,\"target_user\":null}\n"
        "Rules for JSON:\n"
        "- Use double quotes for strings\n"
        "- Use true/false (lowercase)\n"
        "- Use null for missing values\n"
        "- No trailing commas, no extra keys, no extra whitespace before/after the JSON\n"
    )


    resp = llm_generate(
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ],
        max_output_tokens=150,
        temperature=0,
    )

    try:
        resp_dct = json.loads(resp.output_text)
        # print(resp.output_text)
        return resp_dct
    except Exception as e:
        # fallback
        print("Error in json.loads:", repr(e))
        print(resp.output_text)
        print("FAIL")
        return {"time_hint": "unknown", "user_focus": False, "target_user": None}


# ============================================================
# DATABASE FETCHES
# ============================================================

def fetch_day_summary(slice_id):
    pg_cur.execute("""
        SELECT summary_text, summary_embedding
        FROM slices
        WHERE slice_type = 'day'
          AND summary_embedding IS NOT NULL
        ORDER BY start_ts ASC;
    """)

def fetch_completed_months():
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_type = 'month'
          AND summary_embedding IS NOT NULL
        ORDER BY start_ts ASC;
    """)
    return list(pg_cur.fetchall())


def fetch_unparented_weeks():
    """
    Weeks that are not inside any completed month.
    These represent currently active / incomplete months.
    """
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_type = 'week'
          AND summary_embedding IS NOT NULL
          AND parent_slice_ids = '{}';
    """)
    return list(pg_cur.fetchall())


def fetch_weeks_for_month(month_slice_id):
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_type = 'week'
          AND summary_embedding IS NOT NULL
          AND %s = ANY(parent_slice_ids);
    """, (month_slice_id,))
    return list(pg_cur.fetchall())


def fetch_unparented_days():
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_type = 'day'
          AND summary_embedding IS NOT NULL
          AND parent_slice_ids = '{}';
    """)
    return list(pg_cur.fetchall())


def fetch_days_for_week(week_slice_id):
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_type = 'day'
          AND summary_embedding IS NOT NULL
          AND %s = ANY(parent_slice_ids);
    """, (week_slice_id,))
    return list(pg_cur.fetchall())


def fetch_conversations_for_day(day_slice, target_id):
    start_ts = day_slice["start_ts"]
    end_ts = day_slice["end_ts"]

    if target_id is None:
        pg_cur.execute("""
            SELECT conversation_id, summary_embedding, summary_text, mentioned_user_ids
            FROM conversations
            WHERE summary_embedding IS NOT NULL
            AND end_ts IS NOT NULL
            AND start_ts >= %s
            AND end_ts <= %s
            ORDER BY start_ts ASC;
        """, (start_ts, end_ts))
    elif MENTIONS_ENABLED:
        # Include a conversation if target_id either participated in it
        # OR was merely mentioned in it -- a conversation X never spoke in
        # can still be relevant to a query about X (e.g. someone else
        # talking about them), as long as it's within this day's window.
        pg_cur.execute("""
            SELECT c.conversation_id, c.summary_embedding, c.summary_text, c.mentioned_user_ids,
                   (%s = ANY(ch.participants)) AS is_participant
            FROM conversations c
            JOIN chats ch ON ch.chat_id = c.chat_id
            WHERE c.summary_embedding IS NOT NULL
            AND (%s = ANY(ch.participants) OR %s = ANY(c.mentioned_user_ids))
            AND c.end_ts IS NOT NULL
            AND c.start_ts >= %s
            AND c.end_ts <= %s
            ORDER BY c.start_ts ASC;
        """, (target_id, target_id, target_id, start_ts, end_ts))
    else:
        # Mentions disabled -- original participant-only filter.
        pg_cur.execute("""
            SELECT c.conversation_id, c.summary_embedding, c.summary_text, c.mentioned_user_ids,
                   TRUE AS is_participant
            FROM conversations c
            JOIN chats ch ON ch.chat_id = c.chat_id
            WHERE c.summary_embedding IS NOT NULL
            AND %s = ANY(ch.participants)
            AND c.end_ts IS NOT NULL
            AND c.start_ts >= %s
            AND c.end_ts <= %s
            ORDER BY c.start_ts ASC;
        """, (target_id, start_ts, end_ts))


    return list(pg_cur.fetchall())


ZERANK_SHORTLIST_MIN = 15
_ZERANK_MODEL = None


def _get_zerank_model():
    global _ZERANK_MODEL
    if _ZERANK_MODEL is None:
        from sentence_transformers import CrossEncoder
        _ZERANK_MODEL = CrossEncoder("zeroentropy/zerank-1-small", device="cpu", trust_remote_code=True)
    return _ZERANK_MODEL


def zerank_rerank_scores(query, convo_slices):
    """
    Cross-encoder [query, candidate] scores for a shortlist of conversation
    candidates, using each candidate's raw transcript text (same input
    zerank was benchmarked against in eval_cross_encoder.py).
    """
    model = _get_zerank_model()
    pairs = [[query, fetch_conversation_text(c["conversation_id"])] for c in convo_slices]
    return model.predict(pairs)


def fetch_conversation_text(convo_id):
    pg_cur.execute("""
        SELECT text, sender_id
        FROM messages
        WHERE conversation_id = %s
        ORDER BY timestamp ASC;
    """, (convo_id,))
    rows = pg_cur.fetchall()

    out = ""
    for r in rows:
        speaker = lookup_contact_name(r["sender_id"]) or "Unknown"
        out += f"{speaker}: {r['text']}\n"

    return out

def fetch_slice_summary(slice_id: int):
    pg_cur.execute("""
        SELECT
            slice_id,
            slice_type,
            summary_text,
            summary_embedding
        FROM slices
        WHERE slice_id = %s
          AND summary_text IS NOT NULL
          AND summary_embedding IS NOT NULL;
    """, (slice_id,))

    row = pg_cur.fetchone()
    if not row:
        return None

    return {
        "slice_id": row["slice_id"],
        "slice_type": row["slice_type"],
        "text": row["summary_text"],
        "summary_embedding": row["summary_embedding"],
    }


def fetch_user_info_for_slice(slice_id, user_focus=None, target_id=None):
    """
    Fetch user embeddings for a given slice.
    If target_id is provided, filter by user_id as well.
    Returns a list of embedding vectors.
    """
    # print(slice_id, target_id)
    if target_id is None:
        # No user filter
        pg_cur.execute("""
            SELECT summary_embedding, summary_text
            FROM slice_user_embeddings
            WHERE slice_id = %s
        """, (slice_id,))
    else:
        # Filter by user_id
        pg_cur.execute("""
            SELECT summary_embedding, summary_text
            FROM slice_user_embeddings
            WHERE slice_id = %s
              AND user_id = %s
        """, (slice_id, target_id))

    rows = pg_cur.fetchall()
    return rows

def fetch_slices_by_parent(slice_type: str, parent_slice_id):
    """
    Unified parent → child slice fetcher.

    slice_type: type of the CHILD slice you want
                ('week' or 'day')
    parent_slice_id: slice_id of the parent
    """

    if slice_type == "week":
        return fetch_weeks_for_month(parent_slice_id)

    if slice_type == "day":
        return fetch_days_for_week(parent_slice_id)

    raise ValueError(f"Unsupported slice_type for parent fetch: {slice_type}")



def score_item(it, query_vec, user_focus=False, target_id=None):
    """
    Compute a similarity score for a DB row (slice or conversation).

    - If user_focus=False or item has no slice_id:
        use it["summary_embedding"]

    - If user_focus=True and item has slice_id:
        use per-user embeddings for that slice.
        - if target_id is not None: only that user's embeddings
        - else: all user embeddings for that slice

    Returns:
        float score or None if no usable embedding.
    """
    # Conversations: no slice_id → always use summary_embedding
    if not user_focus or "slice_id" not in it:
        best_embedding = it.get("summary_embedding")
        best_embedding = to_float_vector(best_embedding)
        best_score = cosine(query_vec, best_embedding)
        best_summary = it.get("summary_text")
    else:
        slice_id = it["slice_id"]
        user_info = fetch_user_info_for_slice(slice_id, user_focus, target_id)
        # user_embs = [user["summary_embedding"] for user in user_info]

        best_score = None
        best_embedding = None
        best_summary = None

        for info in user_info:
            emb = to_float_vector(info["summary_embedding"])
            score = cosine(query_vec, emb)
            if best_score is None or score > best_score:
                best_score = score
                best_summary = info["summary_text"]
                best_embedding = emb

        # Also consider the slice's global summary if target_id was merely
        # mentioned there, and take whichever score is higher. This can't
        # be a "best_score is None" fallback: target_id may have genuine
        # (but unrelated) per-user activity in this slice on the same day
        # they were also mentioned elsewhere in it, and that unrelated
        # activity would otherwise shadow the real mention-based match by
        # giving best_score a value before the mention path ever runs.
        if MENTIONS_ENABLED and target_id is not None:
            mentioned = it.get("mentioned_user_ids") or []
            if target_id in mentioned and it.get("summary_embedding") is not None:
                mention_embedding = to_float_vector(it["summary_embedding"])
                mention_score = cosine(query_vec, mention_embedding)
                if best_score is None or mention_score > best_score:
                    best_score = mention_score
                    best_summary = it.get("summary_text")
                    best_embedding = mention_embedding

    return best_score, best_summary


def score_participant(it, query_vec, target_id):
    """
    Score a slice using ONLY target_id's own per-user embedding (participant
    activity) -- no fallback to the slice's global/mention embedding. Returns
    (score, summary_text) or (None, None) if target_id has no per-user
    embedding for this slice.
    """
    if "slice_id" not in it:
        return None, None
    user_info = fetch_user_info_for_slice(it["slice_id"], True, target_id)
    if not user_info:
        return None, None
    best_score, best_summary = None, None
    for info in user_info:
        emb = to_float_vector(info["summary_embedding"])
        score = cosine(query_vec, emb)
        if best_score is None or score > best_score:
            best_score, best_summary = score, info["summary_text"]
    return best_score, best_summary


def score_mention(it, query_vec, target_id):
    """
    Score a slice using its global summary_embedding, but ONLY if target_id
    is in its mentioned_user_ids -- this is the "someone else talked about
    target_id here" signal, distinct from target_id's own participant
    activity (score_participant). Returns (score, summary_text) or
    (None, None) if target_id isn't mentioned here or there's no embedding.
    """
    mentioned = it.get("mentioned_user_ids") or []
    if target_id not in mentioned or it.get("summary_embedding") is None:
        return None, None
    emb = to_float_vector(it["summary_embedding"])
    return cosine(query_vec, emb), it.get("summary_text")


def beam_select(items, query_vec, user_focus=False, target_id=None, beam_width=3):
    """
    Score all items and return the beam for this level.

    Default path (no target_id, or mentions disabled): score every item via
    score_item (participant-or-global as appropriate) and take the top
    beam_width -- unchanged from before.

    Person-focused path (MENTIONS_ENABLED and target_id set): participant
    activity and mention activity come from genuinely different data (a
    person's own slice_user_embeddings row vs. someone else's conversation
    that merely names them in the slice's global mentioned_user_ids) and
    were previously merged into one score-per-item via score_item's
    max(participant, mention) fallback, then cut together to beam_width.
    That conflation meant a person mentioned in several unrelated slices
    only ever got ONE of those mentions rescued into the beam (whichever
    had the highest raw cosine score), even when a different, lower-scoring
    mention was the one actually relevant to the current query.

    Fix: keep participant and mention candidates as two separate pools.
    Participant candidates are scored and cut to beam_width, same as
    always. Mention candidates are scored and ALL kept (unioned in,
    uncapped) -- a mention is a much smaller, inherently bounded set
    (only slices where this one person happens to be named), so there's
    no beam-width pressure to apply to it the way there is for the much
    larger participant/topical candidate pool.
    """
    if not (MENTIONS_ENABLED and target_id is not None):
        scored = []
        for it in items:
            s, _ = score_item(it.slice, query_vec, user_focus=user_focus, target_id=target_id)
            if s is not None:
                it.score = s
                scored.append(it)
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:beam_width]

    participant_scored = []
    mention_scored = []
    seen_mention_ids = set()
    for it in items:
        p_score, _ = score_participant(it.slice, query_vec, target_id)
        if p_score is not None:
            it.score = p_score
            participant_scored.append(it)
            continue  # a slice with real participant activity isn't also mention-only

        m_score, _ = score_mention(it.slice, query_vec, target_id)
        if m_score is not None:
            it.score = m_score
            key = it.slice.get("slice_id") or it.slice.get("conversation_id")
            if key not in seen_mention_ids:
                seen_mention_ids.add(key)
                mention_scored.append(it)

    participant_scored.sort(key=lambda x: x.score, reverse=True)
    top_participant = participant_scored[:beam_width]

    mention_scored.sort(key=lambda x: x.score, reverse=True)

    combined = top_participant + mention_scored
    combined.sort(key=lambda x: x.score, reverse=True)
    return combined


def fetch_child_slices(slice_type, parent_slice_id):
    return fetch_slices_by_parent(slice_type, parent_slice_id)

def fetch_unparented_slices(slice_type):
    if slice_type == "month":
        return fetch_completed_months()
    if slice_type == "week":
        return fetch_unparented_weeks()
    if slice_type == "day":
        return fetch_unparented_days()
    return []

def fetch_slice_by_id(slice_id):
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_id = %s
    """, (slice_id,))
    rows = pg_cur.fetchall()
    # print(rows)
    return rows[0]

def fetch_slice_by_exact_window(slice_type, start_ts, end_ts, parent_slices=None):
    """
    Match slice by exact (slice_type, start_ts, end_ts).
    """

    # print(
    #     f"[DEBUG] fetch_slice_by_exact_window | "
    #     f"type={slice_type}, "
    #     f"start={start_ts}, "
    #     f"end={end_ts}"
    # )

    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids
        FROM slices
        WHERE slice_type = %s
          AND start_ts = %s
          AND end_ts = %s
          AND summary_embedding IS NOT NULL;
    """, (slice_type, start_ts, end_ts))

    rows = pg_cur.fetchall()

    # print(
    #     f"[DEBUG] fetch_slice_by_exact_window | "
    #     f"rows_fetched={len(rows)}"
    # )

    # if rows:
    #     for r in rows:
    #         print(
    #             f"[DEBUG]   slice_id={r['slice_id']} "
    #             f"({r['slice_type']} "
    #             f"{r['start_ts']} → {r['end_ts']})"
    #         )
    # else:
    #     print("[DEBUG]   no matching slices found")

    return rows


# Max distance to search for a nearby offset variant when the exact
# time-hint window has no matching slice -- one slice-length per level,
# which naturally covers all defined offsets for that type without
# bleeding into an adjacent period.
SLICE_FALLBACK_TOLERANCE = {
    "day": timedelta(days=1),
    "week": timedelta(days=7),
    "month": timedelta(days=31),
}


def fetch_nearest_slice(slice_type, target_start_ts, max_tolerance):
    """
    Fallback for fetch_slice_by_exact_window: if no slice exists at the
    exact computed window, find the closest existing slice of the same
    type (any offset) within max_tolerance of the target start.
    """
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding, summary_text, mentioned_user_ids,
               ABS(EXTRACT(EPOCH FROM (start_ts - %s))) AS dist_seconds
        FROM slices
        WHERE slice_type = %s
          AND summary_embedding IS NOT NULL
          AND ABS(EXTRACT(EPOCH FROM (start_ts - %s))) <= %s
        ORDER BY dist_seconds ASC
        LIMIT 1;
    """, (target_start_ts, slice_type, target_start_ts, max_tolerance.total_seconds()))

    row = pg_cur.fetchone()
    # if row:
    #     print(
    #         f"[DEBUG] fetch_nearest_slice | no exact match for {slice_type} "
    #         f"at {target_start_ts} -- using nearest slice_id={row['slice_id']} "
    #         f"(start={row['start_ts']}, offset by {row['dist_seconds']/3600:.1f}h)"
    #     )
    # else:
    #     print(f"[DEBUG] fetch_nearest slice | no slice found within tolerance either")
    return row


def fetch_slices(
    slice_type,
    parent_beam_nodes=None,
    include_unparented=True,
    time_hint_slice_data=None,
):
    """
    Fetch slices for a given level, optionally constrained by:
    - parent slices
    - time hint (hard filter)
    """

    candidates = []
    # ---- Time hint override ----
    if time_hint_slice_data and time_hint_slice_data["slice_type"] == slice_type:
        multi_window = len(time_hint_slice_data["slices"]) > 1
        for time_slice in time_hint_slice_data["slices"]:
            starting_slice = fetch_slice_by_exact_window(
                slice_type=slice_type,
                start_ts=time_slice["start_ts"],
                end_ts=time_slice["end_ts"],
                parent_slices=None,
            )
            if starting_slice:
                candidates.append(RouteNode(starting_slice[0], -1, None))
                continue

            # No exact match -- try the nearest existing slice of the same
            # type (any offset) before giving up.
            nearest = fetch_nearest_slice(
                slice_type=slice_type,
                target_start_ts=time_slice["start_ts"],
                max_tolerance=SLICE_FALLBACK_TOLERANCE[slice_type],
            )
            if nearest:
                candidates.append(RouteNode(nearest, -1, None))
            elif not multi_window:
                raise ValueError(f"Time hint provided does not have valid slice")
            # else: this particular window in a multi-window range simply
            # has no data (e.g. before the corpus start) -- skip it rather
            # than aborting the whole range.
        if multi_window and not candidates:
            raise ValueError(f"Time hint provided does not have valid slice")
        return candidates

    # ---- Parent expansion ----
    # print("AAAA")
    if parent_beam_nodes:
        # print("should be running")
        for p in parent_beam_nodes:
            s = p.slice
            # print(s["slice_id"])
            child_slices = fetch_child_slices(slice_type, s["slice_id"])
            # print(len(child_slices))
            for c in child_slices:
                candidates.append(RouteNode(c, -1, p))

    # ---- Unparented ----
    if include_unparented:
        # print("hey.. u shouldnt be doing this")
        unparented_child_slices = fetch_unparented_slices(slice_type)
        for c in unparented_child_slices:
            candidates.append(RouteNode(c, -1, None))

    return candidates


def run_beam_level(
    slice_type,
    query_vec,
    parent_beam_nodes,
    beam_width,
    user_focus,
    target_id,
    time_hint_slice_data=None,
):
    include_unparented = not (time_hint_slice_data)
    # print(time_hint_slice_data)
    # print(slice_type)

    candidates = fetch_slices(
        slice_type=slice_type,
        parent_beam_nodes=parent_beam_nodes,
        include_unparented=include_unparented,
        time_hint_slice_data=time_hint_slice_data,
    )

    if not candidates:
        # print("hmm")
        return []

    return beam_select(
        candidates,
        query_vec,
        user_focus=user_focus,
        target_id=target_id,
        beam_width=beam_width,
    )

def extract_slice_paths(top_convo_nodes):
    days = set()
    weeks = set()
    months = set()

    for node in top_convo_nodes:
        day = node.parent
        if day:
            # print("OOOO")
            days.add(day.slice["slice_id"])
            week = day.parent
            if week:
                # print("AAAA")
                weeks.add(week.slice["slice_id"])
                month = week.parent
                if month:
                    # print("EEE")
                    months.add(month.slice["slice_id"])

    return {
        "day_ids": list(days),
        "week_ids": list(weeks),
        "month_ids": list(months),
    }


def route_query(query: str, top_k, beam_width, time_hint="", use_zerank=False):
    """
    Full pipeline:
        embed → LLM filters → hierarchical beam search → top-k conversations

    Beam levels:
        month → week → day

    Time hint behavior:
        - start traversal at hinted slice_type
        - skip higher levels
        - use exact slice window match
    """

    # -----------------------
    # Step 1+2: LLM-derived filters, Embedding
    # -----------------------
    filt = llm_route_filters(query)
    query = filt["clean_query"]
    # print("Cleaned query: ", query)
    user_focus = filt["user_focus"]
    target_user = filt["target_user"]

    target_id = contact_to_id(target_user) if target_user else None

    query_vec = embed_query(query)

    # -----------------------
    # Step 3: Resolve time hint (if any)
    # -----------------------
    # Precedence: exact date/range (deterministic, no LLM call) -> relative
    # offset template/LLM resolver. Exact-date hints produce their window(s)
    # directly, so time_info is synthesized in the same {"unit", "offsets"}
    # shape the relative path returns, purely so downstream code (e.g.
    # answer_query's ANSWER_LEVELS truncation) doesn't need to branch on how
    # the hint was resolved.
    time_hint_slice_data = None
    time_info = None
    if time_hint != "":
        now = datetime.now().astimezone()
        time_hint_slice_data = resolve_exact_date_hint(time_hint, now)
        if time_hint_slice_data is not None:
            time_info = {"unit": time_hint_slice_data["slice_type"], "offsets": [0]}
        else:
            time_info = llm_time_resolver(time_hint, now)
            time_hint_slice_data = resolve_slice_from_time(
                time_info["unit"],
                time_info["offsets"],
                now,
            )

    # -----------------------
    # Step 4: Hierarchical beam search
    # -----------------------
    beam_search_start = time.time()
    LEVELS = ["month", "week", "day"]

    start_level = (
        time_hint_slice_data["slice_type"]
        if time_hint_slice_data
        else "month"
    )

    start_idx = LEVELS.index(start_level)

    beams = {lvl: [] for lvl in LEVELS}
    parent_beam = None

    for level in LEVELS[start_idx:]:
        beam = run_beam_level(
            slice_type=level,
            query_vec=query_vec,
            parent_beam_nodes=parent_beam,
            beam_width=beam_width,
            user_focus=user_focus,
            target_id=target_id,
            time_hint_slice_data=time_hint_slice_data,
        )

        beams[level] = beam
        parent_beam = beam

        if not beam:
            # print("fr")
            continue

    # print(beams)

    day_beam = beams["day"]
    if not day_beam:
        raise ValueError("No matching day.")

    # -----------------------
    # Step 5: Conversation ranking (top-k)
    # -----------------------
    conv_candidates = []
    seen_conv_ids = set()
    for day in day_beam:
        day_convos = fetch_conversations_for_day(day.slice, target_id)
        for convo in day_convos:
            # The beam can contain multiple day-slice rows (canonical + offset
            # variants) covering overlapping calendar time, which otherwise
            # fetches and scores the same conversation more than once --
            # silently squeezing a distinct candidate out of the final top-k.
            conv_id = convo["conversation_id"]
            if conv_id in seen_conv_ids:
                continue
            seen_conv_ids.add(conv_id)
            conv_candidates.append(RouteNode(convo, -1, day))

    if not conv_candidates:
        raise ValueError("No conversations in matching days.")

    scored_convos = []
    for c in conv_candidates:
        s, _ = score_item(c.slice, query_vec, user_focus=False, target_id=None)
        # conversations always use summary_embedding
        if s is not None:
            c.score = s
            scored_convos.append(c)

    if not scored_convos:
        raise ValueError("No matching conversations.")

    scored_convos.sort(key=lambda x: x.score, reverse=True)

    top_k = max(1, int(top_k))

    if use_zerank:
        # Cheap gemma cosine narrows the (potentially large) candidate pool
        # down to a generous shortlist, then zerank-1-small -- a cross-encoder
        # that scores [query, candidate] pairs directly instead of comparing
        # separately-embedded vectors -- does the precise final selection on
        # that shortlist. eval_cross_encoder.py found zerank-1-small clearly
        # outperforms cosine-only ranking on a 24-item flat benchmark (92%
        # top-1 accuracy, 0/24 fooled by echo distractors, vs. cosine's
        # weaker discrimination on topically-similar-but-wrong candidates).
        # Zerank is too slow (~8s/item) to run over the full candidate pool,
        # so cosine's job is just to produce a safe, generously-sized
        # shortlist for zerank to then pick precisely from.
        shortlist = scored_convos[: max(top_k * 3, ZERANK_SHORTLIST_MIN)]
        zr_scores = zerank_rerank_scores(query, [c.slice for c in shortlist])
        for c, zr_score in zip(shortlist, zr_scores):
            c.score = float(zr_score)
        shortlist.sort(key=lambda x: x.score, reverse=True)
        top_items = shortlist[:top_k]
    else:
        top_items = scored_convos[:top_k]

    results = []
    for convo_node in top_items:
        convo = convo_node.slice
        score = convo_node.score
        conv_id = convo["conversation_id"]
        # print(conv_id)
        # "is_participant" is only present when target_id was set (person-focused
        # query); mention-only means target_id shows up in mentioned_user_ids but
        # the person never actually participated in this conversation.
        is_mention_only = (
            target_id is not None
            and convo.get("is_participant") is False
        )
        results.append(
            {
                "conversation_id": conv_id,
                "score": score,
                "conversation_text": fetch_conversation_text(conv_id),
                "summary_text": convo.get("summary_text"),
                "is_mention_only": is_mention_only,
            }
        )
    beam_search_elapsed = time.time() - beam_search_start

    # -----------------------
    # Final result
    # -----------------------
    return {
        "time_info": time_info,
        "user_focus": user_focus,
        "target_user": target_user,
        "beam_width": beam_width,
        "top_k": top_k,
        "top_k_conversations": results,
         "slice_paths": extract_slice_paths(top_items),
        "beam_search_elapsed_s": beam_search_elapsed,

    }


def scope_judge(query, answer, level):
    prior_level = {"month": "week", "week": "day", "day": "conversation"}
    # resp = client.responses.create(
    #     model="gpt-4.1-mini",
    #     input=[
    #         {"role": "system", "content": SCOPE_JUDGE_SYSTEM_PROMPT},
    #         {"role": "user", "content": f"Question:\n{query}\n\nCurrent Context Scope:\n{prior_level[level]}\n\nProposed Context Scope: {level}\n\nAnswer:\n{answer}"},
    #     ],
    #     max_output_tokens=80,
    # )

    resp_inadequacy = llm_generate(
        input=[
            {
                "role": "system",
                "content": INADEQUACY_JUDGE_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"Current Context Scope:\n{prior_level[level]}\n\n"
                    f"Answer:\n{answer}"
                ),
            },
        ],
        max_output_tokens=40,
    )

    resp_needs_context = llm_generate(
        input=[
            {
                "role": "system",
                "content": NEEDS_BROADER_CONTEXT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"Current Context Scope:\n{prior_level[level]}\n\n"
                    f"Proposed Context Scope:\n{level}"
                ),
            },
        ],
        max_output_tokens=40,
    )

    # return json.loads(resp.output_text)

    inadequacy = json.loads(resp_inadequacy.output_text)
    needs_broader_context = json.loads(resp_needs_context.output_text)
    result = bool(inadequacy["inadequacy"]) or bool(needs_broader_context["needs_broader_context"])
    # print(bool(inadequacy["inadequacy"]))
    # print(bool(needs_broader_context["needs_broader_context"]))
    return result

def is_inadequate(query, answer):
    """
    Standalone adequacy check -- NOT scope_judge(). scope_judge() is built
    around "would widening to {level} help", which assumes a day/week/month
    ladder to widen into; with that ladder removed (see answer_query()'s
    docstring) there's nothing to widen to, so reusing scope_judge() here
    would mean calling its second (NEEDS_BROADER_CONTEXT) LLM call to ask
    about a scope we have no intention of ever retrieving.

    Reuses just the first half of scope_judge()'s logic -- the
    INADEQUACY_JUDGE_SYSTEM_PROMPT call -- fixed at
    current_context_scope="conversation" (the actual scope of what
    query_with_conversations() retrieves), since the answer here never
    had access to anything broader to begin with.
    """
    resp_inadequacy = llm_generate(
        input=[
            {
                "role": "system",
                "content": INADEQUACY_JUDGE_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"Current Context Scope:\nconversation\n\n"
                    f"Answer:\n{answer}"
                ),
            },
        ],
        max_output_tokens=40,
    )
    inadequacy = json.loads(resp_inadequacy.output_text)
    return bool(inadequacy["inadequacy"])


def answer_with_context(query, context_text):
    completion = llm_generate(
        input=[
            {"role": "system", "content": context_text},
            {"role": "user", "content": query},
        ],
        max_output_tokens=400,
        temperature=0,
    )
    return completion.output_text

def query_with_conversations(query, routing):
    top_convos = routing.get("top_k_conversations", [])

    if not top_convos:
        return "I couldn't find any relevant conversations. Please try rephrasing your query or asking about a different time period. Note that you may need to wait until the slice for that day has been created."

    target_user = routing.get("target_user")
    context_blocks = []
    for i, convo in enumerate(top_convos, start=1):
        tag = (
            f" [{target_user} was MENTIONED by others here, but did not participate]"
            if convo.get("is_mention_only")
            else ""
        )
        # Deliberately NOT showing the raw similarity score here --
        # eval_context_presentation.py found the answer-synthesis LLM
        # treats it as a confidence signal and gets misled by small,
        # not-very-meaningful cosine deltas (confirmed with both OpenAI
        # and zerank scores, and even after a real rerank reordered the
        # candidates correctly) -- hiding it measurably improved accuracy
        # on mention-only queries without needing a score at all.
        #
        # Appending the summary (not just the raw transcript) measurably
        # improved accuracy in testing/run_content_mode_benchmark_a.py --
        # the summarizer has already resolved pronouns/cross-references
        # the raw transcript alone doesn't carry, which both fixed
        # misreadings (e.g. "im in da dhall" read as doubt rather than
        # someone being en route) and preserved hedges the raw dialogue
        # alone caused the model to overstate.
        context_blocks.append(
            f"Conversation {i}{tag}:\n{convo['conversation_text']}\n\n"
            f"Summary of Conversation {i} (may include extra context, e.g. "
            f"who a pronoun refers to, that isn't explicit in the raw "
            f"messages above):\n"
            f"{convo.get('summary_text') or '(no summary available)'}"
        )

    context_text = "\n\n".join(context_blocks)
    full_name = USER_PROFILE["full_name"]
    name = USER_PROFILE.get("preferred_name", USER_PROFILE["full_name"])

    system_prompt = (
        "You are an assistant with access to retrieved conversations. "
        "Some conversations are tagged as containing only a MENTION of the "
        "query's target person rather than their direct participation -- treat "
        "such content as secondhand/hearsay and say so explicitly if you rely on it, "
        "rather than presenting it with the same confidence as the person's own words. "
        "Answer the user's question ONLY using the information in the provided conversations. "
        f"If the conversations do not contain the needed information, say so clearly. Note that the person querying is {full_name}, so respond as if you are answering to {name}.\n\n"
        "Conversations:\n" + context_text
    )

    return answer_with_context(query, system_prompt)

def fetch_and_score_summaries(slice_ids, query_vec, user_focus, target_id):
    blocks = []
    # print(user_focus)
    # print(target_id)

    for sid in slice_ids:
        score, summary = score_item(fetch_slice_by_id(sid), query_vec, user_focus, target_id)

        blocks.append(
            {
                "score": score,
                "text": summary
            }
        )

    blocks.sort(key=lambda x: x["score"], reverse=True)
    return blocks


def query_with_slice_level(query, routing, level):
    """
    level: 'day' | 'week' | 'month'
    cumulative: bool
    """

    slice_paths = routing["slice_paths"]
    user_focus = routing["user_focus"]
    target_user = routing["target_user"]
    target_id = contact_to_id(target_user) if target_user else None
    # print(slice_paths)

    query_vec = embed_query(query)

    context_blocks = []

    # Define hierarchy order (broad → narrow)
    HIERARCHY = ["month", "week", "day"]

    # Start from requested level
    start_idx = HIERARCHY.index(level)

    # Walk downward only
    for lvl in HIERARCHY[start_idx:]:
        slice_ids = slice_paths.get(f"{lvl}_ids", [])
        if not slice_ids:
            continue

        blocks = fetch_and_score_summaries(
            slice_ids=slice_ids,
            query_vec=query_vec,
            user_focus=user_focus,
            target_id=target_id,
        )

        for b in blocks:
            # Score deliberately omitted -- see query_with_conversations for why.
            context_blocks.append(
                f"{lvl.upper()} SUMMARY:\n{b['text']}"
            )
    # if level == "month":
    #     print(context_blocks)

    # # Add conversations only if cumulative
    # if cumulative:
    for i, convo in enumerate(routing["top_k_conversations"], 1):
        tag = (
            f" [{target_user} was MENTIONED by others here, but did not participate]"
            if convo.get("is_mention_only")
            else ""
        )
        context_blocks.append(
            f"CONVERSATION {i}{tag}:\n{convo['conversation_text']}"
        )

    # Build system prompt
    full_name = USER_PROFILE["full_name"]
    name = USER_PROFILE.get("preferred_name", full_name)

    system_prompt = (
        "You are an assistant with access to hierarchical memory summaries.\n"
        "Answer the user's question using ONLY the provided information.\n"
        f"The person querying is {full_name}, so respond as if you are answering to {name}.\n\n"
        "Context (from broader to more specific):\n\n"
        + "\n\n".join(context_blocks)
    )

    return answer_with_context(query, system_prompt)
    

def answer_query(query: str, time_hint: str, top_k: int = 5, beam_width: int = 3, use_zerank: bool = False):
    """
    Runs the semantic router, retrieves top_k conversations,
    and then asks an LLM to answer the query based on those conversations.

    No context-expansion ladder (day -> week -> month retry via
    scope_judge()/query_with_slice_level()) -- testing/run_no_expansion_ablation.py
    found it changed only 1/148 answers on the synthetic eval (108/148 with
    the ladder vs 107/148 without), with ZERO difference on person-focused
    queries (78/102 both ways) -- not worth the added latency/complexity,
    and removing it lets week/month (and per-user) slice summary_text be
    deleted after one-time aggregation instead of kept indefinitely (see
    update_slices.py's finalize_slice()).

    Still does ONE retry if the first answer is judged inadequate (via
    is_inadequate(), not scope_judge() -- see its docstring): re-routes
    with beam_width doubled, same time scope, wider candidate pool. This
    widens the SEARCH, not the TIME SCOPE, so it doesn't touch slice
    summaries at all and is unaffected by their deletion.
    """

    routing = route_query(
        query=query,
        top_k=top_k,
        beam_width=beam_width,
        time_hint=time_hint,
        use_zerank=use_zerank,
    )
    answer = query_with_conversations(query, routing)

    if is_inadequate(query, answer):
        routing = route_query(
            query=query,
            top_k=top_k,
            beam_width=beam_width * 2,
            time_hint=time_hint,
            use_zerank=use_zerank,
        )
        answer = query_with_conversations(query, routing)

    return answer
        




# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    while True:
        query = input("\nQuery: ")
        time_hint = input("\nDo you have a specific time window (e.g. \"last week\", \"2 months ago\") as to when you'd like us to search for this in your messages? Press enter to skip.\n")
        print(answer_query(query, time_hint))
