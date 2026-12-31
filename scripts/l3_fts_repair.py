#!/usr/bin/env python3
"""Check and repair the L3 SQLite FTS5 index.

Detect structural damage and drift from messages, then replay the source table
with the original message IDs after taking a consistent SQLite backup.

Usage:
    python scripts/l3_fts_repair.py --dry-run
    python scripts/l3_fts_repair.py --yes
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from hermes_env import bootstrap, env_path, setup_logging
from l3_fts import fts_columns, integrity, mirror_diff, rebuild_fts

HERMES_HOME = bootstrap(__file__)

#: 读 stdin 前必须先声明编码：宿主给 GBK 时，``input()``/``read()`` 拿到的是
#: 乱码或直接抛异常，而这里的确认提示会被读成"别的答案" ⇒ 用户以为按了 y。
#: 仓库惯例（见 ``wb_prompt_hook.py`` 等）。
for _stream in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (ValueError, OSError):  # silent-ok: value-fallback — 流不可 reconfigure（如已被读）就沿用默认编码
            pass

logger = setup_logging("l3_fts_repair")

try:  # 软依赖：脚本也要能在仓库安装之外运行
    from plugin.memory_governed._diag import log_degraded
except ImportError:  # silent-ok: value-fallback — 插件不在 sys.path 上 → 退回普通 logging
    def log_degraded(component: str, reason: str, *, detail: str = "",
                     exc: "Optional[BaseException]" = None) -> None:
        logger.warning("degraded — %s: %s | %s | %s",
                       component, reason, detail, exc)
MEMORY_DIR = env_path("HERMES_MEMORY_DIR", HERMES_HOME / "memory")
L3_DB_PATH = env_path("L3_DB_PATH", MEMORY_DIR / "l3" / "l3.db")
BACKUP_DIR = env_path("L3_BACKUP_DIR", MEMORY_DIR / "l3_backups")


def _status(conn: sqlite3.Connection) -> tuple[str, dict[str, int] | None]:
    result = integrity(conn)
    fields = fts_columns(conn) if result == "ok" else ()
    return result, mirror_diff(conn, fields)._asdict() if fields else None


def _backup(path: Path, kind: str = "pre_fts_repair") -> Path:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    fd, name = tempfile.mkstemp(prefix=f"l3_{kind}_{stamp}_", suffix=".partial", dir=BACKUP_DIR)
    os.close(fd)
    partial = Path(name)
    dest = partial.with_suffix(".db")
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as src, \
             closing(sqlite3.connect(partial)) as dst:
            src.backup(dst)
            if dst.execute("PRAGMA quick_check(messages)").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("Backup messages table failed integrity check")
        partial.rename(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair the L3 FTS5 index")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation")
    parser.add_argument("--keep-backups", type=int, default=3,
                        help="Keep this many FTS-repair backups (default 3)")
    parser.add_argument("--snapshot", action="store_true",
                        help="Take a known-good post-repair snapshot even when "
                             "the index is already healthy")
    args = parser.parse_args()

    if not L3_DB_PATH.exists():
        print(json.dumps({"ok": False, "error": "L3 database not found",
                          "path": str(L3_DB_PATH)}, indent=2))
        return 1

    db_uri = L3_DB_PATH.resolve().as_uri()
    try:
        with closing(sqlite3.connect(db_uri + "?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            before, diff = _status(conn)
    except (sqlite3.Error, OSError) as exc:
        log_degraded("l3_fts_repair", "inspection_failed", exc=exc)
        print(json.dumps({"ok": False, "changed": False, "error": "inspection failed"}, indent=2))
        return 1
    healthy = before == "ok" and diff is not None and not any(diff.values())
    out = {"ok": True, "changed": False, "integrity": before, "mirror": diff}
    if args.dry_run:
        if not healthy:
            out["action"] = "would rebuild messages_fts from messages"
        print(json.dumps(dict(out, dry_run=True), indent=2))
        return 0
    if healthy:
        if args.snapshot:
            out["snapshot"] = str(_backup(L3_DB_PATH, kind="post_fts_repair"))
        print(json.dumps(out, indent=2))
        return 0

    if not args.yes:
        try:
            answer = input("Rebuild the L3 FTS index? [y/N] ").strip().lower()
        except EOFError as e:
            # ``EOFError`` 不是窄类型 ⇒ **必须上报**（确认通道被关掉是环境事实）。
            log_degraded("l3_fts_repair", "confirmation_input_closed", exc=e)
            # 非交互（cron / 重定向）时 ``input()`` 抛 EOFError：旧实现让它冒到
            # 顶层，打一整页 traceback 给用户看（虽然退出码对、零写入）。现在
            # 给一句人话，并指明"要无人值守就显式 --yes"。
            print("not confirmed: no interactive input available "
                  "(stdin closed). Re-run with --yes to proceed unattended.",
                  file=sys.stderr)
            return 1
        if answer not in ("y", "yes"):
            print("aborted")
            return 1

    backup = None
    try:
        with closing(sqlite3.connect(db_uri + "?mode=rw", uri=True, timeout=15)) as conn, conn:
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("BEGIN IMMEDIATE")
            before, diff = _status(conn)
            if before == "ok" and diff is not None and not any(diff.values()):
                print(json.dumps({"ok": True, "changed": False, "integrity": before,
                                  "mirror": diff}, indent=2))
                return 0
            # The write lock prevents changes between the backup and the repair.
            backup = _backup(L3_DB_PATH)
            rebuild_fts(conn)
            after, repaired_diff = _status(conn)
    except (sqlite3.Error, OSError) as exc:
        log_degraded("l3_fts_repair", "repair_failed", exc=exc)
        print(json.dumps({"ok": False, "changed": False, "error": "repair failed",
                          "backup": str(backup) if backup else ""}, indent=2))
        return 1

    try:
        post_snapshot = _backup(L3_DB_PATH, kind="post_fts_repair")
    except (sqlite3.Error, OSError) as exc:
        log_degraded("l3_fts_repair", "post_repair_backup_failed", exc=exc)
        print(json.dumps({"ok": False, "changed": True, "after": after,
                          "backup": str(backup), "error": "post-repair backup failed"}, indent=2))
        return 1
    removed = []
    for pattern in ("l3_pre_fts_repair_*.db", "l3_post_fts_repair_*.db"):
        backups = sorted(BACKUP_DIR.glob(pattern),
                         key=lambda p: p.stat().st_mtime, reverse=True)
        for old in backups[max(1, int(args.keep_backups)):]:
            try:
                old.unlink()
                removed.append(old.name)
            except OSError:  # silent-ok: already-reported — 清理失败不影响修复结果
                pass

    out = {"ok": True, "changed": True, "before": before, "after": after,
           "mirror_before": diff, "mirror_after": repaired_diff,
           "backup": str(backup),
           "post_repair_snapshot": str(post_snapshot),
           "pruned": removed}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
