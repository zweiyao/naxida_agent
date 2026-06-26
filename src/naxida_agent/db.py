"""SQLite 持久层：原神角色信息表。

与 LangGraph checkpointer 共享同一个 db 文件，表互不冲突。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS genshin_characters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    level       INTEGER NOT NULL,
    equipment   TEXT,
    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def _conn(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or config.DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    return c


def init_db(db_path: str | None = None) -> None:
    with _conn(db_path) as c:
        c.execute(_SCHEMA)


def save_character(
    name: str,
    level: int,
    equipment: str = "",
    db_path: str | None = None,
) -> None:
    init_db(db_path)
    with _conn(db_path) as c:
        c.execute(
            """
            INSERT INTO genshin_characters (name, level, equipment, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(name) DO UPDATE SET
                level = excluded.level,
                equipment = excluded.equipment,
                updated_at = CURRENT_TIMESTAMP
            """,
            (name, int(level), equipment or ""),
        )


def list_characters(db_path: str | None = None) -> list[dict]:
    init_db(db_path)
    with _conn(db_path) as c:
        rows = c.execute(
            "SELECT name, level, equipment FROM genshin_characters ORDER BY name"
        ).fetchall()
        return [dict(r) for r in rows]
