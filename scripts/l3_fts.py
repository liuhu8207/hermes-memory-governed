"""Verify and reconstruct the L3 FTS5 mirror from its source messages."""

import re
import sqlite3
from typing import NamedTuple


FIELDS = ("content", "role", "session_id", "timestamp")


class MirrorDiff(NamedTuple):
    missing_ids: int
    extra_ids: int
    mismatched_rows: int


def integrity(conn: sqlite3.Connection) -> str:
    return conn.execute("PRAGMA integrity_check").fetchone()[0]


def fts_columns(conn: sqlite3.Connection) -> tuple[str, ...]:
    return tuple(row[1] for row in conn.execute("PRAGMA table_info(messages_fts)"))


def mirror_diff(conn: sqlite3.Connection, fields: tuple[str, ...]) -> MirrorDiff:
    if "content" not in fields or any(field not in FIELDS for field in fields):
        raise sqlite3.OperationalError("Unsupported messages_fts columns")
    differs = " OR ".join(f"f.{field} IS NOT m.{field}" for field in fields)
    return MirrorDiff(*conn.execute(f"""
        SELECT
            (SELECT count(*) FROM messages m WHERE NOT EXISTS (
                SELECT 1 FROM messages_fts f WHERE f.rowid = m.id)),
            (SELECT count(*) FROM messages_fts f WHERE NOT EXISTS (
                SELECT 1 FROM messages m WHERE m.id = f.rowid)),
            (SELECT count(*) FROM messages m JOIN messages_fts f ON f.rowid = m.id
             WHERE {differs})
    """).fetchone())


def rebuild_fts(conn: sqlite3.Connection) -> None:
    """Replace the index inside the caller's write transaction and verify it."""
    if not conn.in_transaction:
        raise RuntimeError("L3 FTS repair requires an explicit transaction")
    source = {row[1]: row for row in conn.execute("PRAGMA table_info(messages)")}
    if not ("content" in source and "id" in source and
            source["id"][2].upper() == "INTEGER" and source["id"][5] == 1):
        raise sqlite3.OperationalError("Expected messages.id to be an INTEGER primary key")
    check = conn.execute("PRAGMA quick_check(messages)").fetchone()[0]
    if check != "ok":
        raise sqlite3.DatabaseError(f"messages integrity check failed: {check}")

    existing = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'messages_fts'").fetchone()
    fields = fts_columns(conn) if existing else tuple(field for field in FIELDS if field in source)
    if "content" not in fields or any(field not in FIELDS or field not in source for field in fields):
        raise sqlite3.OperationalError("Unsupported messages_fts columns")
    columns = ", ".join(fields)
    if existing:
        # Keep supported legacy column subsets. Refuse a custom tokenizer or
        # external-content table instead of silently changing its semantics.
        schema = re.sub(r'\s+|"', "", (existing[0] or "").lower())
        if schema != f"createvirtualtablemessages_ftsusingfts5({','.join(fields)})":
            raise sqlite3.OperationalError("Unsupported messages_fts table definition")
    conn.execute(f"CREATE VIRTUAL TABLE messages_fts_repair USING fts5({columns})")
    conn.execute(f"""
        INSERT INTO messages_fts_repair(rowid, {columns})
        SELECT id, {columns} FROM messages ORDER BY id
    """)
    if existing:
        conn.execute("DROP TABLE messages_fts")
    conn.execute("ALTER TABLE messages_fts_repair RENAME TO messages_fts")
    conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')")
    result = integrity(conn)
    if result != "ok":
        raise sqlite3.DatabaseError(f"Rebuilt database failed integrity check: {result}")
    if any(mirror_diff(conn, fields)):
        raise sqlite3.DatabaseError("Rebuilt messages_fts does not match messages")
