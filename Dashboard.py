# dashboard.py

import os

# Set Streamlit config BEFORE importing trulens/streamlit
PORT = int(os.getenv("PORT", "8080"))
os.environ.setdefault("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
os.environ.setdefault("STREAMLIT_SERVER_PORT", str(PORT))
os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

from dotenv import load_dotenv
from trulens.core import TruSession
from trulens.dashboard import run_dashboard

load_dotenv()

DB_URL = os.getenv(
    "TRULENS_DB_URL",
    "sqlite:///data/default.sqlite",
)

os.makedirs("data", exist_ok=True)

# ------------------------------------------------------------
# Enable SQLite WAL mode BEFORE opening the TruSession.
#
# RAG_Eval.py is launched right after this process and opens
# the SAME SQLite file concurrently. In the default (rollback
# journal) mode, a writer (RAG_Eval) and a reader (Dashboard)
# can collide with "database is locked". WAL mode allows one
# writer and many readers concurrently without that error.
#
# The setting is persistent on the database file, so
# RAG_Eval.py inherits it automatically — no second pragma
# needed there.
# ------------------------------------------------------------
if DB_URL.startswith("sqlite:///"):
    import sqlite3
    db_path = DB_URL.replace("sqlite:///", "", 1)
    try:
        with sqlite3.connect(db_path) as _conn:
            _conn.execute("PRAGMA journal_mode=WAL;")
            _conn.execute("PRAGMA synchronous=NORMAL;")
        print(f"🔧 SQLite WAL mode enabled for {db_path}")
    except Exception as exc:
        print(f"⚠️ Could not enable WAL mode: {exc}")

print("=" * 60)
print("🚀 Starting TruLens Dashboard")
print("=" * 60)
print(f"📁 Database: {DB_URL}")
print(f"📡 Port: {PORT}")
print("=" * 60)

session = TruSession(database_url=DB_URL)

# No `address` kwarg — Streamlit picks up the env vars above.
run_dashboard(
    session=session,
    port=PORT,
)

print(f"📊 TruLens Dashboard running on port {PORT}")