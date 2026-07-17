"""ActionExecutor tests: validation, timeout, retry, malformed, parallel, metrics."""
from __future__ import annotations

import asyncio
import time

import pytest

from src.actions import ActionRequest, RawToolResult, ResultItem
from src.config import ExecutionConfig, ParamSpec, ParamType, ToolSpec
from src.executor import ActionExecutor
from src.metrics import ExecutionStatus
from src.transports import TransportError
from tests.conftest import ScriptedTransport, make_registry_with_transport


def _tool(name="echo", **kw):
    return ToolSpec(name=name, server="fake", source="filesystem", authority=40,
                    params=(ParamSpec(name="text", type=ParamType.STRING, required=True),),
                    **kw)


def _req(tool="echo", text="hi", **kw):
    return ActionRequest(tool=tool, arguments={"text": text}, **kw)


@pytest.mark.asyncio
async def test_successful_execution(context):
    t = ScriptedTransport()
    t.script("echo", lambda a, c, n: RawToolResult.of_text("OK:" + a["text"]))
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]))
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.SUCCESS
    assert out.result.text == "OK:hi"
    assert out.metrics.attempts == 1
    assert out.metrics.latency_ms >= 0


@pytest.mark.asyncio
async def test_unknown_tool_is_structured_not_raised(context):
    t = ScriptedTransport()
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]))
    out = await ex.execute_one(ActionRequest(tool="nope", arguments={}), context)
    assert out.status is ExecutionStatus.INVALID_REQUEST
    assert "unknown tool" in out.error


@pytest.mark.asyncio
async def test_schema_validation_rejects_missing_arg(context):
    t = ScriptedTransport()
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]))
    out = await ex.execute_one(ActionRequest(tool="echo", arguments={}), context)
    assert out.status is ExecutionStatus.INVALID_REQUEST
    assert "missing required argument" in out.error
    assert not t.calls  # never dispatched


@pytest.mark.asyncio
async def test_timeout_is_enforced(context):
    t = ScriptedTransport()

    async def slow(a, c, n):
        await asyncio.sleep(1.0)
        return RawToolResult.of_text("late")

    t.script("echo", slow)
    cfg = ExecutionConfig(default_timeout_s=0.05, default_max_retries=0)
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]), cfg)
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.TIMEOUT
    assert out.result is None


@pytest.mark.asyncio
async def test_retry_then_success(context):
    t = ScriptedTransport()

    def flaky(a, c, n):
        if n < 3:
            raise TransportError("boom")
        return RawToolResult.of_text("recovered")

    t.script("echo", flaky)
    cfg = ExecutionConfig(default_max_retries=3, retry_base_delay_s=0.001)
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]), cfg)
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.SUCCESS
    assert out.metrics.attempts == 3


@pytest.mark.asyncio
async def test_retry_exhaustion(context):
    t = ScriptedTransport()

    def always_fail(a, c, n):
        raise TransportError("down")

    t.script("echo", always_fail)
    cfg = ExecutionConfig(default_max_retries=2, retry_base_delay_s=0.001)
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]), cfg)
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.RETRY_EXHAUSTED
    assert out.metrics.attempts == 3


@pytest.mark.asyncio
async def test_malformed_response_does_not_crash(context):
    t = ScriptedTransport()

    def bad(a, c, n):
        raise ValueError("totally unexpected")

    t.script("echo", bad)
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]),
                        ExecutionConfig(default_max_retries=1))
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.MALFORMED_RESPONSE
    assert out.error


@pytest.mark.asyncio
async def test_empty_response_terminal(context):
    t = ScriptedTransport()
    t.script("echo", lambda a, c, n: RawToolResult(items=()))
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]))
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.EMPTY


@pytest.mark.asyncio
async def test_tool_error_flag(context):
    t = ScriptedTransport()
    t.script("echo", lambda a, c, n: RawToolResult(
        items=(ResultItem(text="server said no"),), is_error=True))
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]),
                        ExecutionConfig(default_max_retries=0))
    out = await ex.execute_one(_req(), context)
    assert out.status is ExecutionStatus.TOOL_ERROR


@pytest.mark.asyncio
async def test_parallel_execution_is_concurrent(context):
    t = ScriptedTransport()

    async def slow(a, c, n):
        await asyncio.sleep(0.1)
        return RawToolResult.of_text(a["text"])

    t.script("echo", slow)
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]),
                        ExecutionConfig(max_parallelism=8))
    reqs = [_req(text=str(i)) for i in range(5)]
    t0 = time.perf_counter()
    outs = await ex.execute_many(reqs, context)
    elapsed = time.perf_counter() - t0
    assert len(outs) == 5
    assert all(o.status is ExecutionStatus.SUCCESS for o in outs)
    assert elapsed < 0.4  # concurrent, not 5 * 0.1 serial


@pytest.mark.asyncio
async def test_partial_parallel_failure_isolated(context):
    t = ScriptedTransport()

    def mixed(a, c, n):
        if a["text"] == "fail":
            raise TransportError("nope")
        return RawToolResult.of_text(a["text"])

    t.script("echo", mixed)
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]),
                        ExecutionConfig(default_max_retries=0))
    outs = await ex.execute_many(
        [_req(text="ok1"), _req(text="fail"), _req(text="ok2")], context)
    statuses = [o.status for o in outs]
    assert statuses[0] is ExecutionStatus.SUCCESS
    assert statuses[1] in (ExecutionStatus.TRANSPORT_ERROR, ExecutionStatus.RETRY_EXHAUSTED)
    assert statuses[2] is ExecutionStatus.SUCCESS


@pytest.mark.asyncio
async def test_metrics_and_provenance_captured(context):
    t = ScriptedTransport()
    t.script("echo", lambda a, c, n: RawToolResult.of_text("data"))
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]))
    out = await ex.execute_one(_req(step="balance"), context, iteration=2)
    assert out.provenance.source == "filesystem"
    assert out.provenance.authority == 40
    assert out.provenance.request_id
    assert out.metrics.observation_bytes > 0


@pytest.mark.asyncio
async def test_empty_request_list(context):
    t = ScriptedTransport()
    ex = ActionExecutor(make_registry_with_transport(t, [_tool()]))
    assert await ex.execute_many([], context) == []
