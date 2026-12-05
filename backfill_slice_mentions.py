"""
One-off backfill: recompute slices.mentioned_user_ids by unioning in
children's mentioned_user_ids directly (get_lower_mentioned_ids), on top
of whatever was already resolved from the global summary text.

Needed because finalize_slice() previously derived mentioned_user_ids
ONLY by re-extracting mentions from the compressed global summary text,
which silently drops mentions that got summarized out of the rollup even
though they're correctly stored on the child conversation/slice. This
script doesn't re-run any LLM calls or touch summary_text -- it only
recomputes the mentioned_user_ids column, bottom-up (day -> week -> month)
since each level's fix depends on the level below already being correct.
"""

from psycopg2.extras import RealDictCursor
from db import get_pg_connection
from update_slices import get_lower_mentioned_ids

PG_CONN = get_pg_connection()
pg_cur = PG_CONN.cursor(cursor_factory=RealDictCursor)


def backfill_level(slice_type: str):
    pg_cur.execute(
        """
        SELECT slice_id, slice_type, start_ts, end_ts, canonical, mentioned_user_ids
        FROM slices
        WHERE slice_type = %s
          AND canonical = TRUE
          AND summary_text IS NOT NULL
        ORDER BY start_ts ASC;
        """,
        (slice_type,),
    )
    rows = list(pg_cur.fetchall())
    updated = 0

    for row in rows:
        existing = set(int(x) for x in (row["mentioned_user_ids"] or []))
        lower_ids = get_lower_mentioned_ids(row)
        merged = sorted(existing | lower_ids)

        if merged != sorted(existing):
            pg_cur.execute(
                "UPDATE slices SET mentioned_user_ids = %s WHERE slice_id = %s;",
                (merged, row["slice_id"]),
            )
            updated += 1
            print(f"  slice {row['slice_id']} ({slice_type}): {sorted(existing)} -> {merged}")

    PG_CONN.commit()
    print(f"{slice_type}: {updated}/{len(rows)} slices updated")


if __name__ == "__main__":
    for slice_type in ("day", "week", "month"):
        print(f"\nBackfilling {slice_type} slices...")
        backfill_level(slice_type)
