"""Offline contract tests for async transports and ordered audio fan-out."""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from plugin.memory_governed import _embedding, _ingest, _llm, _rerank
from plugin.memory_governed._config import GovernedMemoryConfig


@pytest.fixture
def client(monkeypatch):
    client = MagicMock()
    client.__aenter__.return_value = client
    client.post = AsyncMock()
    client.get = AsyncMock()
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(AsyncClient=lambda: client))
    return client


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("ASYNC_TEST_KEY", "test")
    return SimpleNamespace(base_url="https://asr.invalid/v1", model="m",
                           provider="test", api_key_env="ASYNC_TEST_KEY", enabled=True)


def response(payload):
    return Mock(status_code=200, json=Mock(return_value=payload))


def test_remote_embed_aligns_indexes_and_missing_results(client, endpoint, monkeypatch):
    config = GovernedMemoryConfig()
    config.embedding = endpoint
    monkeypatch.setattr(_embedding.EmbeddingService, "_embed_via_api", lambda *args: [[0.]])
    service = _embedding.EmbeddingService(config)
    client.post.return_value = response({"data": [{"index": 1, "embedding": [2]}]})
    assert asyncio.run(service.aembed(["one", "two"])) == [None, [2.0]]
    assert client.post.await_args.kwargs["json"]["input"] == ["one", "two"]
    client.post.side_effect = OSError("offline")
    assert asyncio.run(service.aembed("one")) is None
    assert "offline" in service.last_error


def test_local_embed_runs_off_event_loop(monkeypatch):
    caller = threading.get_ident()

    def encode(texts):
        assert threading.get_ident() != caller
        return [[len(t)] for t in texts]

    backend = SimpleNamespace(encode=encode, dim=1)
    monkeypatch.setattr(_embedding, "load_embedder", lambda *args: backend)
    config = GovernedMemoryConfig()
    config.embedding = None
    config.vector.backend = "auto"
    service = _embedding.EmbeddingService(config)
    assert asyncio.run(service.aembed("abc")) == [3.]
    assert asyncio.run(service.aembed([])) == []


def test_rerank_preserves_tail_and_falls_back(client, endpoint):
    ranker = _rerank.Reranker(endpoint)
    items = ["one", "two", "three"]
    client.post.return_value = response({"results": [{"index": 1, "relevance_score": 1.0}]})
    assert asyncio.run(ranker.arerank("q", items, 2)) == ["two", "one", "three"]
    assert client.post.await_args.kwargs["json"]["documents"] == items[:2]
    client.post.side_effect = OSError("offline")
    assert asyncio.run(ranker.arerank("q", items)) == items


def test_chat_completion(client, endpoint):
    config = SimpleNamespace(synthesis=endpoint)
    messages = [{"role": "user", "content": "q"}]
    client.post.return_value = response({"choices": [{"message": {"content": "a"}}]})
    assert asyncio.run(_llm.achat_completion(messages, config, max_tokens=7)) == "a"
    assert client.post.await_args.kwargs["json"]["max_tokens"] == 7
    client.post.return_value = response({})
    assert asyncio.run(_llm.achat_completion(messages, config)) is None


def test_fetch_url(client):
    url = "https://pages.invalid/"
    client.get.return_value = Mock(status_code=200, headers={"Content-Type": "text/html"},
                                   text="<title>T</title><p>Hello</p><script>noise</script>")
    result = asyncio.run(_ingest.afetch_url_text(url))
    assert result["title"] == "T"
    assert "Hello" in result["content"] and "noise" not in result["content"]
    client.get.side_effect = OSError("offline")
    assert asyncio.run(_ingest.afetch_url_text(url)) == {"ok": False, "error": "fetch failed: offline"}


@pytest.mark.parametrize("chat", [False, True])
def test_transcribe_audio(client, endpoint, tmp_path, monkeypatch, chat):
    audio = tmp_path / "sample.mp3"
    audio.write_bytes(b"clip")
    endpoint.language = "zh"
    config = SimpleNamespace(asr=endpoint)
    if chat:
        endpoint.api_style = "chat_audio"
        monkeypatch.setattr(_ingest, "probe_audio_duration", lambda path: 1)
        monkeypatch.setattr(_ingest, "_transcode_to_mp3", lambda path, out: path)
        client.post.return_value = response({"choices": [{"message": {"content": "hello"}}]})
        result = asyncio.run(_ingest.atranscribe_audio_auto(str(audio), config))
        assert client.post.await_args.kwargs["json"]["asr_options"] == {"language": "zh"}
        assert client.post.await_args.args == (endpoint.base_url + "/chat/completions",)
    else:
        client.post.return_value = response({"text": "hello"})
        result = asyncio.run(_ingest.atranscribe_audio(str(audio), config))
        assert client.post.await_args.kwargs["files"]["file"] == ("sample.mp3", b"clip", "audio/mpeg")
        assert client.post.await_args.args == (endpoint.base_url + "/audio/transcriptions",)
    assert result == {"ok": True, "path": str(audio), "text": "hello", "model": "m", "truncated": False}


@pytest.mark.parametrize("use_async", [False, True])
def test_chunk_limit_order_and_partial_failures(monkeypatch, use_async):
    chunks = [Path(f"{i}.mp3") for i in range(1, 8)]
    monkeypatch.setattr(_ingest, "probe_audio_duration", lambda path: 1000)
    monkeypatch.setattr(_ingest, "_ffmpeg_tool", lambda name: name)
    monkeypatch.setattr(_ingest, "split_audio", lambda *args: chunks)
    first_four = threading.Barrier(4, timeout=5)
    last_finished = threading.Event()
    lock = threading.Lock()
    active = peak = 0

    def transcribe(path, config, timeout):
        nonlocal active, peak
        index = int(Path(path).stem)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if index <= 4:
                first_four.wait()
            if index <= 3:
                assert last_finished.wait(5)
            if index == 7:
                last_finished.set()
            if index in (2, 6):
                return {"ok": False, "error": f"failure {index}"}
            return {"ok": True, "text": str(index)}
        finally:
            with lock:
                active -= 1

    async def atranscribe(path, config, timeout):
        return await asyncio.to_thread(transcribe, path, config, timeout)

    config = GovernedMemoryConfig()
    if use_async:
        monkeypatch.setattr(_ingest, "atranscribe_audio", atranscribe)
        result = asyncio.run(_ingest.atranscribe_audio_auto("meeting.mp3", config))
    else:
        monkeypatch.setattr(_ingest, "transcribe_audio", transcribe)
        result = _ingest.transcribe_audio_auto("meeting.mp3", config)
    assert peak == 4
    assert result["ok"] is False and result["partial"] is True
    assert result["chunks_failed"] == [2, 6]
    assert result["text"] == "1\n\n3\n\n4\n\n5\n\n7"
    assert result["error"] == "chunk 2/7 failed: failure 2; chunk 6/7 failed: failure 6"
