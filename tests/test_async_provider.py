"""Offline contracts for concurrent recall and async provider dispatch."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from plugin.memory_governed import GovernedMemoryProvider, _ingest
from plugin.memory_governed._config import GovernedMemoryConfig
from plugin.memory_governed._recall import RecallEngine, RecallResult


def test_arecall_overlaps_layers_and_reranks(monkeypatch):
    engine = RecallEngine(GovernedMemoryConfig())
    engine._config.reranking.enabled = True
    engine._config.recall.parallel_timeout_seconds = 10
    loop_thread = threading.get_ident()
    entered = threading.Barrier(4, timeout=5)

    def read(result, *args):
        assert threading.get_ident() != loop_thread
        entered.wait()
        return result

    async def embed(query):
        assert threading.get_ident() == loop_thread
        await asyncio.to_thread(entered.wait)
        return [0.5]

    def search(vector, *, vector_column_name):
        assert threading.get_ident() != loop_thread
        assert (vector, vector_column_name) == ([0.5], "vector")
        return lance_query

    monkeypatch.setattr(engine, "get_l1", lambda: read("rules"))
    monkeypatch.setattr(engine, "_get_l4_result", lambda: read(RecallResult("l4", "persona", 1)))
    monkeypatch.setattr(engine, "_search_l3", lambda q: read([RecallResult("l3", q, .6)]))
    lance_query = Mock()
    lance_query.metric.return_value.limit.return_value.to_list.return_value = [
        {"content": "first", "_distance": .2}, {"content": "second", "_distance": .4},
    ]
    engine._l2_init_attempted = True
    engine._l2_store = SimpleNamespace(search=search)
    engine._embed_fn = Mock(side_effect=AssertionError("synchronous embedding"))
    engine._embed_service = SimpleNamespace(aembed=AsyncMock(side_effect=embed))
    engine._reranker = SimpleNamespace(
        available=True, arerank=AsyncMock(side_effect=lambda q, hits: hits[::-1]),
    )
    results = asyncio.run(engine.arecall("query"))
    assert {r.layer for r in results} == {"l1", "l2", "l3", "l4"}
    l2 = [r for r in results if r.layer == "l2"]
    assert [(r.content, r.metadata["native_score"]) for r in l2] == [
        ("second", .8), ("first", .9),
    ]
    engine._embed_service.aembed.assert_awaited_once_with("query")
    engine._reranker.arerank.assert_awaited_once()
    lance_query.metric.assert_called_once_with("cosine")


def test_search_matches_sync_json():
    provider = GovernedMemoryProvider()
    hits = [RecallResult("l2", "记忆", .99876), RecallResult("l3", "history", .3)]
    provider._recall = SimpleNamespace(
        arecall=AsyncMock(return_value=[RecallResult("l1", "rules", 1)] + hits),
        parallel_recall=Mock(return_value=hits),
    )
    for args in ({}, {"query": "q", "top_k": 1}, {"query": "q"}):
        assert asyncio.run(provider.ahandle_tool_call("governed_search", args)) == (
            provider.handle_tool_call("governed_search", args)
        )
    assert provider._recall.arecall.await_count == 2


@pytest.mark.parametrize("tool,parameter,method", [
    ("fetch", "url", "afetch_url_text"),
    ("transcribe", "path", "atranscribe_audio_auto"),
])
def test_ingest_dispatch(monkeypatch, tool, parameter, method):
    provider = GovernedMemoryProvider()
    call = AsyncMock(return_value={"ok": True, "content": "中文"})
    monkeypatch.setattr(_ingest, method, call)

    def invoke(args):
        return asyncio.run(provider.ahandle_tool_call("governed_kb_" + tool, args))

    assert json.loads(invoke({})) == {"error": f"Missing {parameter} parameter"}
    call.assert_not_awaited()
    assert invoke({parameter: "input"}) == json.dumps(call.return_value, ensure_ascii=False)
    expected = ("input",) if tool == "fetch" else ("input", provider._config)
    call.assert_awaited_once_with(*expected)
    call.side_effect = RuntimeError("offline")
    assert json.loads(invoke({parameter: "input"})) == {"error": f"{tool} failed: offline"}


@pytest.mark.parametrize("tool", [
    "governed_audit", "governed_health", "governed_kb_search", "governed_kb_add",
    "governed_kb_get", "governed_kb_review", "governed_kb_govern",
    "governed_kb_read_file", "unknown",
])
def test_local_dispatch_in_worker(monkeypatch, tool):
    provider = GovernedMemoryProvider()
    loop_thread = threading.get_ident()

    def handle(name, args, **kwargs):
        assert threading.get_ident() != loop_thread
        assert (name, args, kwargs) == (tool, {"id": 3}, {"session_id": "s"})
        return '{"ok": true}'

    monkeypatch.setattr(provider, "handle_tool_call", handle)
    assert asyncio.run(provider.ahandle_tool_call(tool, {"id": 3}, session_id="s")) == '{"ok": true}'


def test_async_hooks_in_worker(monkeypatch):
    provider = GovernedMemoryProvider()
    loop_thread = threading.get_ident()

    def prefetch(query, *, session_id):
        assert threading.get_ident() != loop_thread
        return query + session_id

    def sync_turn(user, assistant, *, session_id, messages):
        assert threading.get_ident() != loop_thread
        assert (user, assistant, session_id, messages) == ("u", "a", "s", [])

    monkeypatch.setattr(provider, "prefetch", prefetch)
    monkeypatch.setattr(provider, "sync_turn", sync_turn)
    assert asyncio.run(provider.aprefetch("q", session_id="s")) == "qs"
    assert asyncio.run(provider.async_turn("u", "a", session_id="s", messages=[])) is None
