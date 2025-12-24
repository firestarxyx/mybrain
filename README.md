MyBrain — Developer Setup (0 → 1)
================================

MyBrain is a local-first system that ingests iMessage conversations, structures
them into conversations and temporal slices (day/week/month), and enables
semantic querying over your personal chat history.

This document walks a new developer from fresh clone to first successful query.


REQUIREMENTS
------------

This project currently requires:

- macOS (for iMessage database access)
- Docker
- Python 3.10+
- An OpenAI API key

If you are not on macOS, message ingestion will not work, but you can still
develop and test routing/query logic.


STEP 1 — CLONE THE REPOSITORY
----------------------------

git clone https://github.com/AniM824/mybrain.git
cd mybrain


STEP 2 — START INFRASTRUCTURE (POSTGRES + ADMINER)
--------------------------------------------------

We use Docker to run Postgres with pgvector enabled.

docker compose up -d

This starts:
- Postgres on localhost:5432
- Adminer (DB UI) on http://localhost:8080
- PostgresML on http://localhost:8081 (optional)


STEP 3 — INITIALIZE THE DATABASE
--------------------------------

Run the setup script:

./setup.sh

This will:
- Enable the pgvector extension
- Load the database schema
- Initialize system metadata rows

You only need to do this once.


STEP 4 — CREATE YOUR USER PROFILE
---------------------------------

Create a local config file:

cp user_profile.example.json user_profile.json

Edit user_profile.json:

{
  "full_name": "Your Full Name",
  "preferred_name": "Your Name",
  "timezone": "America/Los_Angeles",

  "postgres": {
    "host": "localhost",
    "port": 5432,
    "dbname": "mybrain",
    "user": "mybrain",
    "password": "mybrain"
  }
}

This file controls:
- How the assistant addresses you
- Database connection info


STEP 5 — LOCATE YOUR IMESSAGE DATABASE (chat.db)
------------------------------------------------

Apple stores iMessage data in a local SQLite database.

Default location:
~/Library/Messages/chat.db

To inspect it, download:

DB Browser for SQLite
https://sqlitebrowser.org/dl/

Open chat.db using DB Browser.


STEP 6 — CHOOSE WHERE TO START SCRAPING MESSAGES
------------------------------------------------

MyBrain ingests messages incrementally.
You need to decide where to start.

Recommendation:
Start from ~1–2 weeks ago to limit initial load.

How to find a starting ROWID:

1. Open chat.db in DB Browser
2. Go to "Browse Data" → table: message
3. Sort by the "date" column (descending)
4. Find a row from ~1–2 weeks ago
5. Note its ROWID


STEP 7 — SET INITIAL ROW IDS IN POSTGRES
----------------------------------------

Open Adminer:
http://localhost:8080

Login:
- System: PostgreSQL
- Server: postgres
- Username: mybrain
- Password: mybrain
- Database: mybrain

Run this SQL:

UPDATE system_metadata
SET value = '<ROWID>'
WHERE key IN (
  'last_processed_rowid',
  'last_conversation_created_rowid'
);

Replace <ROWID> with the value you chose.

IMPORTANT:
Both values should be the SAME on initialization.


STEP 8 — RUN THE PIPELINE
-------------------------

MyBrain has a single orchestrator that handles:
- Message ingestion
- Conversation grouping
- Conversation summarization
- Temporal slicing (day/week/month)

Run:

python run_pipeline.py

Leave this running while ingesting data.


STEP 9 — VERIFY DATA USING ADMINER
----------------------------------

Use Adminer to inspect tables:
- messages
- conversations
- slices
- slice_user_embeddings

This is the fastest way to sanity-check ingestion.


STEP 10 — QUERY YOUR MEMORY
---------------------------

Start the query interface:

python route_query.py

Example queries:
- What did I talk to John about last week?
- What plans did I make yesterday?
- When did I discuss moving?

The system:
1. Routes the query through time slices
2. Retrieves relevant conversations
3. Answers using only retrieved context


MENTAL MODEL
------------

High-level data flow:

chat.db (SQLite)
  ↓
messages (Postgres)
  ↓
conversations (semantic summaries)
  ↓
slices (day → week → month)
  ↓
semantic routing + retrieval


DEBUGGING TIPS
--------------

- slice_debug.txt logs slice summaries
- Use Adminer for SQL inspection
- If something seems missing:
  - Check system_metadata
  - Confirm run_pipeline.py is running
  - Confirm your OpenAI API key is set


NOTES & LIMITATIONS
-------------------

- Single-user, local system
- No cloud sync
- No authentication
- macOS only (for ingestion)

This is intentional.


FINAL NOTE
----------

This project is built as a powerful internal tool, not a polished product.

If something feels confusing, that’s a signal the documentation should improve.
