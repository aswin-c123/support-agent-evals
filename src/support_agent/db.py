"""SQLite-backed store for the retail domain.

Each entity (user, order, product) is stored as one JSON document keyed by its id.
That keeps the tool logic simple while giving us a real database file per trial,
which we can snapshot and compare to grade the final state.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

TABLES = ("users", "orders", "products")
_CLONE_LOCK = threading.Lock()


class RetailDB:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # ---- construction -------------------------------------------------
    @classmethod
    def from_json(cls, json_path: str | Path, db_path: str = ":memory:") -> "RetailDB":
        data = json.loads(Path(json_path).read_text())
        conn = sqlite3.connect(db_path, check_same_thread=False)
        for table in TABLES:
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, doc TEXT NOT NULL)")
            conn.executemany(
                f"INSERT OR REPLACE INTO {table} (id, doc) VALUES (?, ?)",
                ((k, json.dumps(v)) for k, v in data[table].items()),
            )
        conn.commit()
        return cls(conn)

    def clone(self) -> "RetailDB":
        """Fresh in-memory copy, so each trial starts from the same state."""
        new = sqlite3.connect(":memory:", check_same_thread=False)
        with _CLONE_LOCK:  # the base DB is shared across runner threads
            self.conn.backup(new)
        return RetailDB(new)

    # ---- access -------------------------------------------------------
    def get(self, table: str, key: str) -> dict | None:
        row = self.conn.execute(f"SELECT doc FROM {table} WHERE id = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, table: str, key: str, doc: dict) -> None:
        self.conn.execute(
            f"INSERT OR REPLACE INTO {table} (id, doc) VALUES (?, ?)", (key, json.dumps(doc))
        )
        self.conn.commit()

    def all(self, table: str):
        for key, doc in self.conn.execute(f"SELECT id, doc FROM {table} ORDER BY id"):
            yield key, json.loads(doc)

    # ---- grading helpers ---------------------------------------------
    def snapshot(self) -> dict:
        return {t: dict(self.all(t)) for t in TABLES}

    def state_hash(self) -> str:
        canonical = json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()
