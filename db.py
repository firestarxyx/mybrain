import os
import psycopg2
from psycopg2.extras import RealDictCursor
from user_profile import USER_PROFILE

def get_pg_connection():
    cfg = USER_PROFILE["postgres"]

    # PGDATABASE override lets synthetic/eval tooling point at a separate
    # test database (e.g. "mybrain_test") without ever touching the real
    # ingested message history in the default "mybrain" database.
    dbname = os.environ.get("PGDATABASE", cfg["dbname"])

    # print("DEBUG POSTGRES CONFIG:")
    # print({
    #     "host": cfg["host"],
    #     "port": cfg["port"],
    #     "dbname": dbname,
    #     "user": cfg["user"],
    # })


    return psycopg2.connect(
        host=cfg["host"],
        port=cfg["port"],
        dbname=dbname,
        user=cfg["user"],
        password=cfg["password"],
        cursor_factory=RealDictCursor,
    )
