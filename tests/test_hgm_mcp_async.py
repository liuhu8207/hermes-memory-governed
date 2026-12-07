"""Offline tests for the newline-delimited MCP transport."""
import asyncio
import io
import json
import os
import sys
import threading
import time
from importlib.util import find_spec

import pytest

from scripts import hgm_mcp as server


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HGM_MCP_LOG", "0")
    monkeypatch.setattr(server, "_agent", lambda: "test-agent")


def tool_line(index):
    return json.dumps({"jsonrpc": "2.0", "id": index, "method": "tools/call",
                       "params": {"name": "slow", "arguments": {"index": index}}}) + "\n"


def responses(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_slow_tools_overlap(monkeypatch):
    delay = 0.4

    def slow(args):
        time.sleep(delay)
        return str(args["index"])

    monkeypatch.setitem(server.HANDLERS, "slow", slow)
    stdout = io.StringIO()
    start = time.monotonic()
    assert asyncio.run(server.serve_async(io.StringIO(tool_line(1) + tool_line(2)), stdout)) == 0
    assert time.monotonic() - start < delay * 1.7
    assert {r["id"]: r["result"]["content"][0]["text"] for r in responses(stdout)} == {
        1: "1", 2: "2"}


def test_concurrency_limit_and_intact_output(monkeypatch):
    class SplitWriter(io.StringIO):
        flushes = 0

        def write(self, frame):
            middle = len(frame) // 2
            super().write(frame[:middle])
            time.sleep(0.003)
            super().write(frame[middle:])
            return len(frame)

        def flush(self):
            self.flushes += 1
            super().flush()

    active = peak = 0
    wave = asyncio.Event()

    async def reply(msg):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 3:
            wave.set()
        await asyncio.wait_for(wave.wait(), timeout=3)
        await asyncio.sleep(0.01)
        active -= 1
        return server._result(msg["id"], "完整\n" * 1000)

    monkeypatch.setattr(server, "handle_async", reply)
    stdout = SplitWriter()
    stdin = io.StringIO("".join(tool_line(i) for i in range(24)))
    assert asyncio.run(server.serve_async(stdin, stdout, max_concurrency=3)) == 0
    assert peak == 3
    assert stdout.flushes == 24
    assert sorted(responses(stdout), key=lambda r: r["id"]) == [
        server._result(i, "完整\n" * 1000) for i in range(24)]


def test_errors_are_isolated(capsys):
    stdin = io.StringIO(
        '{invalid\n{"method":"initialize","id":1,"params":[1]}\n'
        '{"method":"notifications/initialized"}\n{"method":"ping","id":2}\n')
    stdout = io.StringIO()
    assert asyncio.run(server.serve_async(stdin, stdout)) == 0
    frames = responses(stdout)
    assert len(frames) == 3
    by_id = {r["id"]: r for r in frames}
    assert by_id[None] == server._error(None, -32700, "parse error")
    assert by_id[1]["error"]["code"] == -32603
    assert "AttributeError" in capsys.readouterr().err
    assert by_id[2] == server._result(2, {})


def test_eof_drains_inflight_response(monkeypatch):
    eof = threading.Event()

    class Input(io.StringIO):
        def readline(self):
            line = super().readline()
            if not line:
                eof.set()
            return line

    async def run():
        release = asyncio.Event()

        async def delayed(msg):
            await release.wait()
            return server._result(msg["id"], "done")

        monkeypatch.setattr(server, "handle_async", delayed)
        stdout = io.StringIO()
        task = asyncio.create_task(server.serve_async(Input(tool_line(7)), stdout))
        try:
            assert await asyncio.to_thread(eof.wait, 3)
            assert not task.done()
            assert stdout.getvalue() == ""
        finally:
            release.set()
        assert await asyncio.wait_for(task, timeout=3) == 0
        assert responses(stdout) == [server._result(7, "done")]

    asyncio.run(run())


@pytest.mark.skipif(os.name != "nt" or find_spec("numpy") is None,
                    reason="Windows pipe regression during native NumPy import")
def test_native_import_replies_while_client_keeps_stdin_open():
    script = """
import asyncio
from scripts import hgm_mcp

def echo(args):
    import numpy
    return args["index"]

hgm_mcp.HANDLERS["slow"] = echo
hgm_mcp._agent = lambda: "test-agent"
raise SystemExit(asyncio.run(hgm_mcp.serve_async()))
"""

    async def run():
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", script, cwd=server.REPO,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            frame = json.loads(tool_line(1))
            frame["params"]["arguments"]["index"] = "读" * 5000
            proc.stdin.write((json.dumps(frame, ensure_ascii=False) + "\n").encode())
            await proc.stdin.drain()
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
            assert json.loads(line)["result"]["content"][0]["text"] == "读" * 5000
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise
        assert proc.returncode == 0

    asyncio.run(run())
