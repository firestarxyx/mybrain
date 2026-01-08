import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime
import numpy as np
from openai import OpenAI
from handle_to_contact import lookup_contact_name
from handle_to_contact import contact_to_id
import json
from update_slices import day_anchor_from, week_anchor_from, month_add, month_slice_end, month_slice_start, month_anchor_from
from datetime import timedelta
from user_profile import USER_PROFILE
from db import get_pg_connection
from typing import Optional
from dataclasses import dataclass

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)
client = OpenAI()

def rebuild_slice_hierarchy_completed_only():
    print("🔄 Resetting slice hierarchy...")

    # --------------------------------------------------
    # 1. CLEAR EXISTING HIERARCHY (authoritative reset)
    # --------------------------------------------------
    pg_cur.execute("""
        UPDATE slices
        SET parent_slice_ids = '{}',
            child_slice_ids  = '{}';
    """)
    PG_CONN.commit()

    print("✅ Hierarchy cleared.")
    pg_cur.execute("""
        SELECT slice_id, slice_type, start_ts, end_ts
        FROM slices
        WHERE end_ts <= NOW();
    """)
    slices = pg_cur.fetchall()

    # Index by type
    by_type = {
        "month": [],
        "week": [],
        "day": [],
    }

    for s in slices:
        by_type[s["slice_type"]].append(s)

    def set_arrays(slice_id, parents, children):
        pg_cur.execute("""
            UPDATE slices
            SET parent_slice_ids = %s,
                child_slice_ids  = %s
            WHERE slice_id = %s;
        """, (parents, children, slice_id))

    # ---------------------------
    # MONTH → WEEK
    # ---------------------------
    for month in by_type["month"]:
        children = [
            week["slice_id"]
            for week in by_type["week"]
            if week["start_ts"] >= month["start_ts"]
            and week["end_ts"]   <= month["end_ts"]
        ]

        if not children:
            continue

        set_arrays(month["slice_id"], [], children)

        for cid in children:
            pg_cur.execute("""
                UPDATE slices
                SET parent_slice_ids = ARRAY[%s]
                WHERE slice_id = %s;
            """, (month["slice_id"], cid))

    # ---------------------------
    # WEEK → DAY
    # ---------------------------
    for week in by_type["week"]:
        children = [
            day["slice_id"]
            for day in by_type["day"]
            if day["start_ts"] >= week["start_ts"]
            and day["end_ts"]   <= week["end_ts"]
        ]

        if not children:
            continue

        # Fetch existing parents (month)
        pg_cur.execute("""
            SELECT parent_slice_ids
            FROM slices
            WHERE slice_id = %s;
        """, (week["slice_id"],))
        parents = pg_cur.fetchone()["parent_slice_ids"]

        set_arrays(week["slice_id"], parents, children)

        for cid in children:
            pg_cur.execute("""
                UPDATE slices
                SET parent_slice_ids = (
                    SELECT ARRAY(
                        SELECT DISTINCT UNNEST(parent_slice_ids || %s)
                    )
                )
                WHERE slice_id = %s;
            """, ([week["slice_id"]], cid))

    PG_CONN.commit()
    print("✔ Slice hierarchy rebuilt (completed slices only).")

rebuild_slice_hierarchy_completed_only()
