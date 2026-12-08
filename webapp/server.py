"""
Local web server for the query screen: a thin FastAPI wrapper around the
existing route_query()/answer_query() pipeline (strategy A + conversation+
summary, now the default in route_query.py) plus the full debug_query_trace
strategies as opt-in alternates for comparison.

Also serves the ingestion screen: collects the user's name + a start date,
writes user_profile.json, then runs backfill_messages_from_date() +
update_conversations_once() + update_slices_once() in a background thread
(merge/append into whatever's already in the DB -- does not wipe), polled
via /api/ingestion/status since a real backfill can take hours.

Serves the static frontend (webapp/static/) and the query + ingestion
endpoints.

Usage: python3 webapp/server.py
Then open http://localhost:8420
"""
import json
import os
import sys
import threading
import time
import traceback
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import route_query as rq
from db import get_pg_connection
from handle_to_contact import lookup_contact_name
from user_profile import USER_PROFILE

app = FastAPI()

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PROFILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "user_profile.json")

FULL_NAME = USER_PROFILE["full_name"]

BUFFER_SIZE = 50  # messages of surrounding context on each side


class QueryRequest(BaseModel):
    query: str
    time_hint: str = ""


class AnswerRequest(BaseModel):
    request_id: str


# Caches routing + the cleaned query between /api/query/retrieve and
# /api/query/answer so the (slow) beam search only runs once per query,
# instead of the frontend having to wait for both retrieval AND answer
# generation before showing anything -- retrieval is fast, answer
# generation is the slow part, so splitting lets conversations render
# first while the answer is still being generated.
_pending_queries = {}
_pending_queries_lock = threading.Lock()


class SetupStartRequest(BaseModel):
    start_date: str  # YYYY-MM-DD
    full_name: str
    preferred_name: str


# Historical backfill (one-shot, from the setup wizard's chosen start date)
# and the live/continuous pipeline (no date -- runs forever, polling for new
# messages) are two different things sharing one status dict.
ingestion_state = {
    "status": "idle",  # idle | running | done | error  (one-shot backfill, setup only)
    "phase": None,      # backfill | conversations | slices
    "started_at": None,
    "error": None,
}
ingestion_lock = threading.Lock()

# Continuous live pipeline: runs forever once started (after setup), polling
# for new messages/conversations/slices every POLL_INTERVAL seconds. Paused
# via a threading.Event the loop checks each tick -- pausing stops new work
# from starting but doesn't kill the thread, so resuming just clears the
# event again.
PIPELINE_POLL_INTERVAL = 60  # seconds
pipeline_state = {
    "running": False,   # whether the background thread has been started at all
    "paused": False,
    "last_tick_at": None,
    "error": None,
}
pipeline_lock = threading.Lock()
pipeline_pause_event = threading.Event()  # set() == paused


def _table_count(table):
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*) AS cnt FROM {table}")
    return cur.fetchone()["cnt"]


def _summarized_count():
    """
    Conversation rows are created as soon as their first message arrives
    (while still "open") and only get summary_text once
    check_for_stale_conversations() closes/summarizes them -- so a plain
    COUNT(*) on conversations looks frozen while real summarization work
    is happening. This is the metric that actually reflects progress
    during the "conversations" phase.
    """
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS cnt FROM conversations WHERE summary_text IS NOT NULL")
    return cur.fetchone()["cnt"]


def _set_slice_cutoff(start_date):
    """
    Pins slice creation/finalization to never walk back further than the
    setup wizard's chosen start date -- without this, update_slices.py
    anchors from the true earliest message in the DB (which can be years
    before anyone asked to backfill), so every pipeline tick would keep
    re-processing ancient unfinalized backlog instead of just new activity.
    """
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO system_metadata (key, value)
        VALUES ('slice_cutoff_ts', %s)
        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
    """, (f"{start_date}T00:00:00+00:00",))
    conn.commit()


def _run_setup_backfill(start_date):
    """One-shot historical backfill for the setup wizard: seeds the DB from
    a user-chosen start date. Runs once, then the continuous live pipeline
    takes over for anything after that."""
    from backfill_messages_from_date import backfill_from_date
    from update_conversations import update_conversations_once
    from update_slices import update_slices_once

    try:
        with ingestion_lock:
            ingestion_state["status"] = "running"
            ingestion_state["phase"] = "backfill"
            ingestion_state["error"] = None

        _set_slice_cutoff(start_date)
        backfill_from_date(start_date)

        with ingestion_lock:
            ingestion_state["phase"] = "conversations"
        update_conversations_once()

        with ingestion_lock:
            ingestion_state["phase"] = "slices"
        update_slices_once()

        with ingestion_lock:
            ingestion_state["status"] = "done"
            ingestion_state["phase"] = None

        _start_live_pipeline()
    except Exception:
        with ingestion_lock:
            ingestion_state["status"] = "error"
            ingestion_state["error"] = traceback.format_exc()


def _run_live_pipeline():
    """Continuous background ingestion: mirrors run_pipeline.py's infinite
    poll loop (update_messages_once -> update_conversations_once ->
    update_slices_once -> sleep), but pausable via pipeline_pause_event
    instead of running unconditionally forever."""
    from scrape_new_msg import update_messages_once
    from update_conversations import update_conversations_once
    from update_slices import update_slices_once

    print("[pipeline] background thread started", flush=True)
    while True:
        if pipeline_pause_event.is_set():
            time.sleep(1)
            continue
        try:
            print("[pipeline] tick starting", flush=True)
            update_messages_once()
            print("[pipeline] messages done", flush=True)
            update_conversations_once()
            print("[pipeline] conversations done", flush=True)
            update_slices_once()
            print("[pipeline] slices done", flush=True)
            with pipeline_lock:
                pipeline_state["last_tick_at"] = time.time()
                pipeline_state["error"] = None
        except Exception:
            print("[pipeline] tick FAILED:", flush=True)
            print(traceback.format_exc(), flush=True)
            with pipeline_lock:
                pipeline_state["error"] = traceback.format_exc()

        for _ in range(PIPELINE_POLL_INTERVAL):
            if pipeline_pause_event.is_set():
                break
            time.sleep(1)


def _start_live_pipeline():
    with pipeline_lock:
        if pipeline_state["running"]:
            return
        pipeline_state["running"] = True
    pipeline_pause_event.clear()
    thread = threading.Thread(target=_run_live_pipeline, daemon=True)
    thread.start()


def fetch_conversation_with_buffer(conversation_id):
    """
    Fetches the conversation's own messages plus up to BUFFER_SIZE messages
    immediately before and after it in the same chat thread. message_id is
    a global id interleaved across all chats (not densely packed within one
    chat_id), so the buffer can't be found via +/- N on message_id directly
    -- instead this ranks every message within the chat by timestamp order
    (ROW_NUMBER), finds the conversation's own rank range, and selects
    BUFFER_SIZE ranks on either side of it. Returns a list of {sender, text,
    is_self, in_conversation} dicts in chronological order.
    """
    conn = get_pg_connection()
    cur = conn.cursor()

    cur.execute(
        "SELECT chat_id, MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts "
        "FROM messages WHERE conversation_id = %s GROUP BY chat_id",
        (conversation_id,),
    )
    bounds = cur.fetchone()
    if bounds is None or bounds["min_ts"] is None:
        return []
    chat_id, min_ts, max_ts = bounds["chat_id"], bounds["min_ts"], bounds["max_ts"]

    cur.execute(
        """
        WITH ranked AS (
            SELECT sender_id, text, timestamp,
                   (timestamp >= %s AND timestamp <= %s) AS in_conversation,
                   ROW_NUMBER() OVER (ORDER BY timestamp ASC) AS rn
            FROM messages
            WHERE chat_id = %s
        ),
        bounds AS (
            SELECT MIN(rn) AS lo, MAX(rn) AS hi
            FROM ranked WHERE in_conversation
        )
        SELECT ranked.sender_id, ranked.text, ranked.in_conversation
        FROM ranked, bounds
        WHERE ranked.rn >= bounds.lo - %s AND ranked.rn <= bounds.hi + %s
        ORDER BY ranked.timestamp ASC
        """,
        (min_ts, max_ts, chat_id, BUFFER_SIZE, BUFFER_SIZE),
    )
    rows = cur.fetchall()

    bubbles = []
    for r in rows:
        sender = lookup_contact_name(r["sender_id"]) or "Unknown"
        bubbles.append({
            "sender": sender,
            "text": r["text"],
            "is_self": sender == FULL_NAME,
            "in_conversation": bool(r["in_conversation"]),
        })
    return bubbles


@app.post("/api/query/retrieve")
def query_retrieve(req: QueryRequest):
    try:
        routing = rq.route_query(
            query=req.query, top_k=5, beam_width=3, time_hint=req.time_hint,
        )
    except ValueError:
        return {
            "request_id": None,
            "conversations": [],
            "source_conversation_id": None,
            "no_data": True,
        }

    conversations = []
    for c in routing["top_k_conversations"]:
        # Display-only filter: a low cosine score means it's unlikely to be
        # relevant and is just noise in the conversations panel. Doesn't
        # touch routing["top_k_conversations"] itself -- that's cached
        # as-is below and still used in full for answer generation, so this
        # filter can't silently change what the answer LLM sees.
        if c.get("score", 1.0) < 0.2:
            continue
        conversations.append({
            "conversation_id": c["conversation_id"],
            "is_mention_only": c.get("is_mention_only", False),
            "bubbles": fetch_conversation_with_buffer(c["conversation_id"]),
        })

    request_id = str(uuid.uuid4())
    with _pending_queries_lock:
        _pending_queries[request_id] = {
            "query": req.query,
            "routing": routing,
            "time_hint": req.time_hint,
        }

    return {
        "request_id": request_id,
        "conversations": conversations,
        "source_conversation_id": conversations[0]["conversation_id"] if conversations else None,
        "no_data": False,
    }


@app.post("/api/query/answer")
def query_answer(req: AnswerRequest):
    with _pending_queries_lock:
        pending = _pending_queries.pop(req.request_id, None)

    if pending is None:
        return {"answer": "This query has expired -- please ask again."}

    query = pending["query"]
    routing = pending["routing"]
    time_hint = pending.get("time_hint", "")

    # No context-expansion ladder -- see route_query.answer_query()'s
    # docstring for why (testing/run_no_expansion_ablation.py: 1/148
    # accuracy difference, 0 on person-focused queries). Still retries
    # once with doubled beam_width if the first answer is inadequate --
    # same as route_query.answer_query(), duplicated here since this
    # endpoint builds its own routing/answer flow instead of calling
    # answer_query() directly.
    answer = rq.query_with_conversations(query, routing)

    if rq.is_inadequate(query, answer):
        beam_width = routing.get("beam_width", 3)
        routing = rq.route_query(
            query=query,
            top_k=routing.get("top_k", 5),
            beam_width=beam_width * 2,
            time_hint=time_hint,
            use_zerank=False,
        )
        answer = rq.query_with_conversations(query, routing)

    return {"answer": answer}


@app.post("/api/ingestion/start")
def start_ingestion(req: SetupStartRequest):
    """One-time setup wizard only: seeds the DB via a historical backfill
    from the chosen start date, then hands off to the continuous live
    pipeline. Not used by the dashboard -- the dashboard just has
    pause/resume for the already-running live pipeline."""
    with ingestion_lock:
        if ingestion_state["status"] == "running":
            return {"ok": False, "error": "Ingestion is already running."}

    with open(PROFILE_PATH, "r", encoding="utf-8") as f:
        profile = json.load(f)
    profile["full_name"] = req.full_name
    profile["preferred_name"] = req.preferred_name
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    with ingestion_lock:
        ingestion_state["started_at"] = time.time()

    thread = threading.Thread(target=_run_setup_backfill, args=(req.start_date,), daemon=True)
    thread.start()

    return {"ok": True}


@app.get("/api/ingestion/status")
def ingestion_status():
    with ingestion_lock:
        state = dict(ingestion_state)

    state["counts"] = {
        "messages": _table_count("messages"),
        "conversations": _table_count("conversations"),
        "conversations_summarized": _summarized_count(),
        "slices": _table_count("slices"),
    }
    if state["started_at"]:
        state["elapsed_seconds"] = time.time() - state["started_at"]
    else:
        state["elapsed_seconds"] = 0
    return state


@app.post("/api/pipeline/pause")
def pause_pipeline():
    pipeline_pause_event.set()
    with pipeline_lock:
        pipeline_state["paused"] = True
    return {"ok": True}


@app.post("/api/pipeline/resume")
def resume_pipeline():
    with pipeline_lock:
        already_running = pipeline_state["running"]
        pipeline_state["paused"] = False
    if not already_running:
        _start_live_pipeline()
    else:
        pipeline_pause_event.clear()
    return {"ok": True}


@app.get("/api/pipeline/status")
def pipeline_status():
    with pipeline_lock:
        state = dict(pipeline_state)
    return state


@app.get("/api/ingestion/stats")
def ingestion_stats():
    """
    Dashboard stats for the "already set up" ingestion screen: not a
    one-time setup wizard, just a live read of what's in the DB, usable
    whether or not a background ingestion run is currently active.
    """
    conn = get_pg_connection()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) AS cnt FROM messages")
    message_count = cur.fetchone()["cnt"]

    cur.execute("SELECT COUNT(*) AS cnt FROM conversations")
    conversation_count = cur.fetchone()["cnt"]

    cur.execute("SELECT COUNT(DISTINCT DATE(timestamp)) AS cnt FROM messages")
    days_covered = cur.fetchone()["cnt"]

    cur.execute("SELECT MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts FROM messages")
    row = cur.fetchone()

    with ingestion_lock:
        running = ingestion_state["status"] == "running"
        phase = ingestion_state["phase"]
    with pipeline_lock:
        pipeline_running = pipeline_state["running"]
        pipeline_paused = pipeline_state["paused"]

    if message_count > 0:
        _start_live_pipeline()

    return {
        "has_data": message_count > 0,
        "message_count": message_count,
        "conversation_count": conversation_count,
        "days_covered": days_covered,
        "earliest": row["min_ts"].isoformat() if row["min_ts"] else None,
        "latest": row["max_ts"].isoformat() if row["max_ts"] else None,
        "ingestion_running": running,
        "ingestion_phase": phase,
        "pipeline_running": pipeline_running,
        "pipeline_paused": pipeline_paused,
    }


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8420)
