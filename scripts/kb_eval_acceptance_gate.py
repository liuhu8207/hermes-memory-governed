#!/usr/bin/env python3
"""Run the acceptance-set KB retrieval gate for daily maintenance.

This is deliberately a thin wrapper around ``kb_eval.py``: the evaluation
contract lives in one place, and cron only supplies the local paths that must
never be committed (the private entity map lives under ``$HERMES_HOME/evals``).
A non-zero exit means the acceptance baseline regressed; the daily maintenance
wrapper surfaces that as a failed cron step.

``--dry-run`` prints the resolved command and exits without calling the network
or the vector store. ``cron_memory_daily.py`` uses it so orchestration checks
stay side-effect free.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from hermes_env import bootstrap, resolve_repo

HERMES_HOME = bootstrap(__file__)
REPO = resolve_repo(__file__)
TITLE_MAP = HERMES_HOME / "evals" / "entity_map.json"
GOLD = REPO / "evals" / "retrieval_gold.acceptance.json"
BASELINE = REPO / "evals" / "baseline.acceptance.json"


def _required_asset(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"{label} not found: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run kb_eval set B against the acceptance baseline")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the command without running it")
    parser.add_argument("--max-drop", type=float, default=0.02,
                        help="allowed metric drop (passed through to kb_eval)")
    args = parser.parse_args()

    _required_asset(TITLE_MAP, "private title map")
    _required_asset(GOLD, "acceptance gold set")
    _required_asset(BASELINE, "acceptance baseline")

    cmd = [
        sys.executable,
        str(REPO / "scripts" / "kb_eval.py"),
        "--gold", str(GOLD),
        "--set", "B",
        "--top-k", "5",
        "--title-map", str(TITLE_MAP),
        "--baseline", str(BASELINE),
        "--max-drop", str(args.max_drop),
    ]
    if args.dry_run:
        print(json.dumps({"ok": True, "dry_run": True, "command": cmd},
                         ensure_ascii=False, indent=2))
        return 0

    env = dict(os.environ)
    env["HERMES_HOME"] = str(HERMES_HOME)
    env["HGM_REPO"] = str(REPO)
    result = subprocess.run(cmd, check=False, cwd=str(REPO), env=env)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
