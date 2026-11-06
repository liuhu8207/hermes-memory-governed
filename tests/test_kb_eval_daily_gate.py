# -*- coding: utf-8 -*-
"""Daily-maintenance acceptance gate: run the gate, skip honestly when absent."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "cron_memory_daily.py"


def _load():
    scripts_dir = str(SCRIPT.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("cron_daily_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _env_with_home(tmp_path):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "governed_memory.json").write_text(json.dumps({
        "embedding": {"api_key_env": "HGM_TEST_KEY"},
        "reranking": {"enabled": True},
    }), encoding="utf-8")
    return dict(os.environ, HERMES_HOME=str(home), HGM_TEST_KEY="test")


def test_kb_gate_is_in_daily_steps():
    mod = _load()
    labels = [step.label for step in mod.STEPS]
    assert "kb-gate" in labels
    assert labels.index("kb-gate") < labels.index("health")


def test_kb_gate_preflight_skips_without_private_title_map(tmp_path):
    mod = _load()
    env = _env_with_home(tmp_path)
    reason = mod._kb_gate_preflight(
        mod.Step("kb-gate", "kb_eval_acceptance_gate.py"), env)
    assert reason and "private title map" in reason


def test_kb_gate_preflight_skips_without_embedding_key(tmp_path):
    mod = _load()
    env = _env_with_home(tmp_path)
    env.pop("HGM_TEST_KEY")
    (Path(env["HERMES_HOME"]) / "evals").mkdir()
    (Path(env["HERMES_HOME"]) / "evals" / "entity_map.json").write_text(
        "{}", encoding="utf-8")
    reason = mod._kb_gate_preflight(
        mod.Step("kb-gate", "kb_eval_acceptance_gate.py"), env)
    assert reason and "embedding key env" in reason


def test_non_gate_step_is_never_preflighted(tmp_path):
    mod = _load()
    assert mod._kb_gate_preflight(
        mod.Step("health", "memory_health_report.py"), {}) is None
