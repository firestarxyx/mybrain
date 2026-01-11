import psycopg2
from psycopg2.extras import RealDictCursor
from user_profile import USER_PROFILE

def get_pg_connection():
    cfg = USER_PROFILE["postgres"]

    # print("DEBUG POSTGRES CONFIG:")
    # print({
    #     "host": cfg["host"],
    #     "port": cfg["port"],
    #     "dbname": cfg["dbname"],
    #     "user": cfg["user"],
    # })


    return psycopg2.connect(
        host=cfg["host"],
        port=cfg["port"],
        dbname=cfg["dbname"],
        user=cfg["user"],
        password=cfg["password"],
        cursor_factory=RealDictCursor,
    )
