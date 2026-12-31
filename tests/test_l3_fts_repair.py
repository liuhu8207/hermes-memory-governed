import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest


@pytest.fixture
def repair(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "l3_fts_repair.py"
    spec = importlib.util.spec_from_file_location("l3_fts_repair_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    db = tmp_path / "l3.db"
    backups = tmp_path / "backups"
    monkeypatch.setattr(module, "L3_DB_PATH", db)
    monkeypatch.setattr(module, "BACKUP_DIR", backups)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)")
        conn.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(content)")
        conn.execute("INSERT INTO messages VALUES (1, 'old fact'), (42, 'new fact')")
        conn.execute("INSERT INTO messages_fts(rowid, content) VALUES (1, 'old fact')")
    return module, db, backups


def test_repair_replays_missing_id_even_when_sqlite_reports_ok(repair, monkeypatch, capsys):
    module, db, _ = repair
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)

    monkeypatch.setattr(sys, "argv", ["l3_fts_repair.py", "--yes"])
    assert module.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["changed"]
    assert result["mirror_before"]["missing_ids"] == 1
    assert result["mirror_after"]["missing_ids"] == 0
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'new'").fetchall() == [(42,)]
        assert conn.execute("SELECT * FROM messages ORDER BY id").fetchall() == [(1, "old fact"), (42, "new fact")]
    with closing(sqlite3.connect(result["backup"])) as conn:
        assert conn.execute("SELECT rowid FROM messages_fts").fetchall() == [(1,)]


def test_dry_run_identifies_drift_without_creating_backup(repair, monkeypatch, capsys):
    module, _, backups = repair
    monkeypatch.setattr(sys, "argv", ["l3_fts_repair.py", "--dry-run", "--snapshot"])
    assert module.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["changed"]
    assert result["mirror"]["missing_ids"] == 1
    assert not backups.exists()


def test_failed_validation_rolls_back_live_index_replacement(repair, monkeypatch, capsys):
    module, db, _ = repair
    rebuild = module.rebuild_fts

    def fail_after_replacement(conn):
        rebuild(conn)
        raise sqlite3.DatabaseError("simulated verification failure")

    monkeypatch.setattr(module, "rebuild_fts", fail_after_replacement)
    monkeypatch.setattr(sys, "argv", ["l3_fts_repair.py", "--yes"])
    assert module.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["changed"]
    assert Path(result["backup"]).is_file()
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT rowid FROM messages_fts").fetchall() == [(1,)]
        assert conn.execute("SELECT count(*) FROM messages").fetchone() == (2,)
