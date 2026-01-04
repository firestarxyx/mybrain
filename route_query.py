import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime
import numpy as np
from openai import OpenAI
from handle_to_contact import lookup_contact_name
from handle_to_contact import contact_to_id
import json
from update_slices import day_anchor_from, week_anchor_from, month_add, month_slice_end, month_anchor_from
from datetime import timedelta
from user_profile import USER_PROFILE
from db import get_pg_connection

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)
client = OpenAI()


# ============================================================
# UTILITIES
# ============================================================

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
    res = client.embeddings.create(
        model="text-embedding-3-large",
        input=q,
        dimensions=1536
    )
    return res.data[0].embedding


# ============================================================
# LLM QUERY FILTERING (TIME + USER)
# ============================================================


def llm_time_resolver(query: str, now_dt: datetime) -> dict:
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
        "- offset: integer relative to the CURRENT period\n"
        "  (0=current, -1=previous, -2=two ago, etc)\n"
        "Rules:\n"
        "- If no time reference exists, return unit=none.\n"
        "- Resolve phrases like 'on Thursday' to the MOST RECENT matching day.\n"
        "- Do NOT guess if ambiguous; lower confidence instead.\n"
        "- Use lowercase true/false/null only if needed.\n\n"
        "Examples:\n"
        "- 'yesterday' → {\"unit\":\"day\",\"offset\":-1}\n"
        "- 'on Thursday' → resolve relative to now\n"
        "- 'earlier this week' → {\"unit\":\"week\",\"offset\":0}\n"
        "- 'last month' → {\"unit\":\"month\",\"offset\":-1}\n"
        "- 'what have I been doing?' → {\"unit\":\"none\",\"offset\":0}\n"
    )

    resp = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        max_output_tokens=100,
    )

    raw = resp.output_text.strip()


    try:
        data = json.loads(raw)
    except Exception as e:
        print("Time resolver JSON error:", e)
        print(raw)
        return {"unit": "none", "offset": 0}

    # Hard safety clamps
    if data.get("unit") not in ("day", "week", "month", "none"):
        data["unit"] = "none"
    if not isinstance(data.get("offset"), int):
        data["offset"] = 0

    print(data)

    return data


def resolve_slice_from_time(unit: str, offset: int, now_dt: datetime):
    if unit == "none":
        return None

    if unit == "day":
        start = day_anchor_from(now_dt) + timedelta(days=offset)
        end = start + timedelta(days=1)

    elif unit == "week":
        start = week_anchor_from(now_dt) + timedelta(weeks=offset)
        end = start + timedelta(weeks=1)

    elif unit == "month":
        start = month_add(month_anchor_from(now_dt), offset)
        end = month_slice_end(start)

    else:
        return None
    
    # start = start.astimezone(timezone.utc)
    # end = end.astimezone(timezone.utc)
    
    print(unit, start, end)

    return {
        "slice_type": unit,
        "start_ts": start,
        "end_ts": end
    }


def llm_route_filters(query: str):
    """
    Extracts:
      - likely time target from the query
      - whether to prefer user summaries
      - which user (if any)
    """
    system_prompt = (
        "You are a classifier that extracts routing metadata for a memory retrieval system.\n"
        "Determine:\n"
        "1. A `time_hint`.\n"
        "   `time_hint` must refer to WHEN the relevant information would appear in stored messages (iMessage logs),\n"
        "   i.e., the time of the conversation/interaction/decision being discussed.\n"
        "   \n"
        "   CRITICAL RULE:\n"
        "   - Only return a time_hint if the query is explicitly asking about a past conversation, message, decision, or interaction\n"
        "     that occurred in messages.\n"
        "   - If the query is asking about a real-world event/fact (travel, attendance, who went with me, what happened) and only\n"
        "     provides the time of the event (not the time we talked about it), return 'unknown' even if the event time is in the past.\n"
        "   \n"
        "   Therefore, do NOT use event-time phrases ('last Sunday', 'in January', etc.) as time_hint unless the question is\n"
        "   clearly about messages from that time (e.g., 'what did we talk about last Sunday').\n"
        "\n"
        "   Examples (time_hint):\n"
        "   - 'who did I talk to last Thursday about X' -> 'last Thursday'\n"
        "   - 'what did we decide yesterday' -> 'yesterday'\n"
        "   - 'what plans did we make last week' -> 'last week'\n"
        "   - 'what did we talk about last Sunday' -> 'last Sunday'\n"
        "   - 'where am I going next Sunday' -> 'unknown' (future)\n"
        "   - 'what did John say about going next Sunday' -> 'unknown' unless the query specifies WHEN John said it\n"
        "\n"
        "   If unclear or not a message-time hint, return 'unknown'.\n"

        "2. A `user_focus`: true/false (keep lowercase).\n"
        "   true if the answer to the query would be found in interactions with a specific person.\n"
        "\n"
        "3. A `target_user`: the person's name if applicable, otherwise null.\n"
        "Return STRICT JSON ONLY in the format:\n"
        "{\"time_hint\":\"...\",\"user_focus\":true,\"target_user\":null}\n"
        "Rules for JSON:\n"
        "- Use double quotes for strings\n"
        "- Use true/false (lowercase)\n"
        "- Use null for missing values\n"
        "- No trailing commas, no extra keys, no extra whitespace before/after the JSON\n"
    )


    resp = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ],
        max_output_tokens=150,
    )

    try:
        resp_dct = json.loads(resp.output_text)
        print(resp.output_text)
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

def fetch_completed_months():
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding
        FROM slices
        WHERE slice_type = 'month'
          AND summary_embedding IS NOT NULL
        ORDER BY start_ts ASC;
    """)
    return list(pg_cur.fetchall())


def fetch_unparented_weeks():
    """
    Weeks that are not inside a completed month.
    These represent currently active / incomplete months.
    """
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding
        FROM slices
        WHERE slice_type = 'week'
          AND summary_embedding IS NOT NULL
          AND parent_slice_id IS NULL;
    """)
    return list(pg_cur.fetchall())


def fetch_weeks_for_month(month_slice_id):
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding
        FROM slices
        WHERE slice_type = 'week'
          AND parent_slice_id = %s
          AND summary_embedding IS NOT NULL;
    """, (month_slice_id,))
    return list(pg_cur.fetchall())


def fetch_unparented_days():
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding
        FROM slices
        WHERE slice_type = 'day'
          AND summary_embedding IS NOT NULL
          AND parent_slice_id IS NULL;
    """)
    return list(pg_cur.fetchall())


def fetch_days_for_week(week_slice_id):
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding
        FROM slices
        WHERE slice_type = 'day'
          AND parent_slice_id = %s
          AND summary_embedding IS NOT NULL;
    """, (week_slice_id,))
    return list(pg_cur.fetchall())


def fetch_conversations_for_day(day_slice):
    start_ts = day_slice["start_ts"]
    end_ts = day_slice["end_ts"]

    pg_cur.execute("""
        SELECT conversation_id, summary_embedding
        FROM conversations
        WHERE summary_embedding IS NOT NULL
          AND end_ts IS NOT NULL
          AND start_ts >= %s
          AND end_ts <= %s
        ORDER BY start_ts ASC;
    """, (start_ts, end_ts))

    return list(pg_cur.fetchall())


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

def fetch_user_embeddings_for_slice(slice_id, target_id=None):
    """
    Fetch user embeddings for a given slice.
    If target_id is provided, filter by user_id as well.
    Returns a list of embedding vectors.
    """
    # print(slice_id, target_id)
    if target_id is None:
        # No user filter
        pg_cur.execute("""
            SELECT summary_embedding
            FROM slice_user_embeddings
            WHERE slice_id = %s
        """, (slice_id,))
    else:
        # Filter by user_id
        pg_cur.execute("""
            SELECT summary_embedding
            FROM slice_user_embeddings
            WHERE slice_id = %s
              AND user_id = %s
        """, (slice_id, target_id))

    rows = pg_cur.fetchall()
    # print(len(rows))

    return [r["summary_embedding"] for r in rows if r["summary_embedding"]]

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
    if (not user_focus) or ("slice_id" not in it):
        emb = it.get("summary_embedding")
        if emb is None:
            print("what the")
            return None
        emb = to_float_vector(emb)
        return cosine(query_vec, emb)

    # Slices with user_focus=True → use user embeddings
    slice_id = it["slice_id"]
    user_embs = fetch_user_embeddings_for_slice(slice_id, target_id)

    if not user_embs:
        print("hello")
        return None

    best_score = None
    for emb in user_embs:
        emb = to_float_vector(emb)
        score = cosine(query_vec, emb)
        if best_score is None or score > best_score:
            best_score = score

    return best_score


def beam_select(items, query_vec, user_focus=False, target_id=None, beam_width=3):
    """
    Score all items and return the top `beam_width` as a list of (score, item),
    sorted by score desc.
    """
    
    #print(len(items))
    scored = []
    for it in items:
        s = score_item(it, query_vec, user_focus=user_focus, target_id=target_id)
        # print(s)
        if s is not None:
            scored.append((s, it))

    scored.sort(key=lambda x: x[0], reverse=True)
    #print(len(scored))
    return scored[:beam_width]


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

def fetch_slice_by_exact_window(slice_type, start_ts, end_ts, parent_slices=None):
    """
    Match slice by exact (slice_type, start_ts, end_ts).
    """

    print(
        f"[DEBUG] fetch_slice_by_exact_window | "
        f"type={slice_type}, "
        f"start={start_ts}, "
        f"end={end_ts}"
    )

    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts, summary_embedding
        FROM slices
        WHERE slice_type = %s
          AND start_ts = %s
          AND end_ts = %s
          AND summary_embedding IS NOT NULL;
    """, (slice_type, start_ts, end_ts))

    rows = pg_cur.fetchall()

    print(
        f"[DEBUG] fetch_slice_by_exact_window | "
        f"rows_fetched={len(rows)}"
    )

    if rows:
        for r in rows:
            print(
                f"[DEBUG]   slice_id={r['slice_id']} "
                f"({r['slice_type']} "
                f"{r['start_ts']} → {r['end_ts']})"
            )
    else:
        print("[DEBUG]   no matching slices found")

    return rows


def fetch_slices(
    slice_type,
    parent_slices=None,
    include_unparented=True,
    time_hint_slice_data=None,
):
    """
    Fetch slices for a given level, optionally constrained by:
    - parent slices
    - time hint (hard filter)
    """

    #print(f"[DEBUG] fetch_slices | slice_type={slice_type}, include_unparented={include_unparented}")

    # ---- Time hint override ----
    if time_hint_slice_data and time_hint_slice_data["slice_type"] == slice_type:
        return fetch_slice_by_exact_window(
            slice_type=slice_type,
            start_ts=time_hint_slice_data["start_ts"],
            end_ts=time_hint_slice_data["end_ts"],
            parent_slices=parent_slices,
        )

    candidates = []


    # ---- Parent expansion ----
    if parent_slices:
        for s in parent_slices:
            candidates.extend(fetch_child_slices(slice_type, s["slice_id"]))

    # ---- Unparented ----
    if include_unparented:
        candidates.extend(fetch_unparented_slices(slice_type))

    return candidates


def run_beam_level(
    slice_type,
    query_vec,
    parent_beam,
    beam_width,
    user_focus,
    target_id,
    time_hint_slice_data=None,
):
    parent_slices = [s for _, s in parent_beam] if parent_beam else None

    include_unparented = not (
        time_hint_slice_data and
        time_hint_slice_data["slice_type"] == slice_type
    )

    candidates = fetch_slices(
        slice_type=slice_type,
        parent_slices=parent_slices,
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


def route_query(query: str, top_k, beam_width):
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
    # Step 1: Embedding
    # -----------------------
    query_vec = embed_query(query)

    # -----------------------
    # Step 2: LLM-derived filters
    # -----------------------
    filt = llm_route_filters(query)
    time_hint = filt["time_hint"]
    user_focus = filt["user_focus"]
    target_user = filt["target_user"]

    target_id = contact_to_id(target_user) if target_user else None

    # -----------------------
    # Step 3: Resolve time hint (if any)
    # -----------------------
    time_hint_slice_data = None
    if time_hint != "unknown":
        now = datetime.now().astimezone()
        time_info = llm_time_resolver(time_hint, now)
        time_hint_slice_data = resolve_slice_from_time(
            time_info["unit"],
            time_info["offset"],
            now,
        )

    # -----------------------
    # Step 4: Hierarchical beam search
    # -----------------------
    LEVELS = ["month", "week", "day"]

    start_level = (
        time_hint_slice_data["slice_type"]
        if time_hint_slice_data
        else "month"
    )
    # print(start_level)

    start_idx = LEVELS.index(start_level)

    beams = {lvl: [] for lvl in LEVELS}
    parent_beam = None

    for level in LEVELS[start_idx:]:
        # print('running')
        beam = run_beam_level(
            slice_type=level,
            query_vec=query_vec,
            parent_beam=parent_beam,
            beam_width=beam_width,
            user_focus=user_focus,
            target_id=target_id,
            time_hint_slice_data=time_hint_slice_data,
        )

        beams[level] = beam
        parent_beam = beam

        #if not beam:
            #break

    # print(beams)

    day_beam = beams["day"]
    if not day_beam:
        raise ValueError("No matching day.")

    # -----------------------
    # Step 5: Conversation ranking (top-k)
    # -----------------------
    conv_candidates = []
    for _, day in day_beam:
        conv_candidates.extend(fetch_conversations_for_day(day))

    if not conv_candidates:
        raise ValueError("No conversations in matching days.")

    scored_convos = []
    for c in conv_candidates:
        s = score_item(c, query_vec, user_focus=False, target_id=None)
        # conversations always use summary_embedding
        if s is not None:
            scored_convos.append((s, c))

    if not scored_convos:
        raise ValueError("No matching conversations.")

    scored_convos.sort(key=lambda x: x[0], reverse=True)

    top_k = max(1, int(top_k))
    top_items = scored_convos[:top_k]

    results = []
    for score, convo in top_items:
        conv_id = convo["conversation_id"]
        results.append(
            {
                "conversation_id": conv_id,
                "score": score,
                "conversation_text": fetch_conversation_text(conv_id),
            }
        )

    # -----------------------
    # Final result
    # -----------------------
    return {
        "time_hint": time_hint,
        "user_focus": user_focus,
        "target_user": target_user,
        "month_score": beams["month"][0][0] if beams["month"] else None,
        "week_score": beams["week"][0][0] if beams["week"] else None,
        "day_score": beams["day"][0][0] if beams["day"] else None,
        "beam_width": beam_width,
        "top_k": top_k,
        "top_k_conversations": results,
    }



def answer_query(query: str, top_k: int = 5, beam_width: int = 3):
    """
    Runs the semantic router, retrieves top_k conversations,
    and then asks an LLM to answer the query based on those conversations.
    """

    # 1. Run the hierarchical beam-search router
    try:
        routing = route_query(
            query=query,
            top_k=top_k,
            beam_width=beam_width
        )
    except ValueError as e:
        # Handle cases where no relevant conversations were found
        error_msg = str(e)
        return f"I couldn't find any relevant conversations. {error_msg} Please try rephrasing your query or asking about a different time period. Note that you may need to wait until the slice for that day has been created."
    
    # print(routing)
    top_convos = routing.get("top_k_conversations", [])

    if not top_convos:
        return "I couldn't find any relevant conversations. Please try rephrasing your query or asking about a different time period. Note that you may need to wait until the slice for that day has been created."

    # 2. Build a context string for the LLM
    # Each conversation becomes a numbered block
    context_blocks = []
    for i, convo in enumerate(top_convos, start=1):
        context_blocks.append(
            f"Conversation {i} (score={convo['score']:.4f}):\n{convo['conversation_text']}"
        )

    context_text = "\n\n".join(context_blocks)
    full_name = USER_PROFILE["full_name"]
    name = USER_PROFILE.get("preferred_name", USER_PROFILE["full_name"])

    # 3. Send everything to OpenAI
    system_prompt = (
        "You are an assistant with access to retrieved conversations. "
        "Answer the user's question ONLY using the information in the provided conversations. "
        f"If the conversations do not contain the needed information, say so clearly. Note that the person querying is {full_name}, so respond as if you are answering to {name}.\n\n"
        "Conversations:\n" + context_text
    )

    # print(context_text)

    completion = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        max_output_tokens=400
    )

    # 4. Return the LLM answer
    return completion.output_text



# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    while True:
        q = input("\nQuery: ")
        print(answer_query(q))
