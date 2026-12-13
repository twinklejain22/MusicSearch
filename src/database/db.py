import json
import logging
import re
import sqlite3
from pathlib import Path

import requests
from sqlalchemy import create_engine, text

log = logging.getLogger(__name__)

SQL_URL = ("https://raw.githubusercontent.com/lerocha/chinook-database/"
           "master/ChinookDatabase/DataSources/Chinook_Sqlite.sql")
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
SQL_FILE = CACHE_DIR / "chinook.sql"
DB_FILE = CACHE_DIR / "chinook.db"


def _ensure_database() -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    if DB_FILE.exists():
        return
    if not SQL_FILE.exists():
        log.info("Downloading Chinook SQL script")
        r = requests.get(SQL_URL, timeout=30)
        r.raise_for_status()
        SQL_FILE.write_text(r.text, encoding="utf-8")
    con = sqlite3.connect(DB_FILE)
    con.executescript(SQL_FILE.read_text(encoding="utf-8"))
    con.close()


_ensure_database()
engine = create_engine(f"sqlite:///{DB_FILE}")


def run_query_safe(sql: str, params: dict | None = None) -> str:
    """Run a parameterized query and return rows as a JSON string."""
    with engine.connect() as conn:
        rows = conn.execute(text(sql), params or {}).mappings().all()
    return json.dumps([dict(r) for r in rows], default=str)


def normalize_phone(phone) -> str:
    """Strip non-digits, keeping a leading + for international numbers."""
    if not phone:
        return ""
    phone = str(phone).strip()
    prefix = "+" if phone.startswith("+") else ""
    return prefix + re.sub(r"\D", "", phone)


def verify_database() -> dict:
    with engine.connect() as conn:
        tables = conn.execute(text(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'")).scalar()
        customers = conn.execute(text("SELECT COUNT(*) FROM Customer")).scalar()
    return {"healthy": tables > 0 and customers > 0,
            "table_count": tables, "customer_count": customers}