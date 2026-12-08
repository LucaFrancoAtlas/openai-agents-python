"""A nested approval whose tool already started must not be offered again after a cancel/timeout.

When a resumed child is cancelled or timed out while its approved tool runs, the parent's
default ``failure_error_function`` turns the child's fail-closed error into tool output. The
stored nested result still carries the old approval, so the runner offered the same approval on
every later resume. An approval whose tool never started must still be offered again.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

import pytest

from agents import Agent, ModelBehaviorError, RunConfig, Runner, RunState, function_tool
from agents.testing import ScriptedModel, assistant_message, function_call

CONFIG = RunConfig(tracing_disabled=True)


def _steps(first: Any) -> list[Any]:
    return [[first]] + [[assistant_message("done")]] * 4


def _build(tools_for_leaf: list[Any], *, depth: int, timeout: bool) -> Agent[Any]:
    leaf = Agent(
        name="leaf",
        model=ScriptedModel(_steps(function_call("charge", {"amount": 42}, call_id="charge"))),
        tools=tools_for_leaf,
    )
    agent_tool = leaf.as_tool("pay", "Run the payment agent.")
    tool_name = "pay"
    if depth == 2:
        middle = Agent(
            name="middle",
            model=ScriptedModel(_steps(function_call("pay", {"input": "go"}, call_id="pay"))),
            tools=[agent_tool],
        )
        agent_tool = middle.as_tool("delegate", "Run the middle agent.")
        tool_name = "delegate"
    if timeout:
        agent_tool.timeout_seconds = 0.2
    return Agent(
        name="parent",
        model=ScriptedModel(_steps(function_call(tool_name, {"input": "go"}, call_id="outer"))),
        tools=[agent_tool],
    )


async def _approve_all(state: RunState[Any, Any]) -> RunState[Any, Any]:
    for item in state.get_interruptions():
        state.approve(item)
    return state


async def _maybe_round_trip(
    agent: Agent[Any], state: RunState[Any, Any], round_trip: bool
) -> RunState[Any, Any]:
    if not round_trip:
        return state
    return await RunState.from_json(agent, state.to_json())


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("round_trip", [False, True], ids=["live", "json"])
async def test_started_nested_approval_is_not_offered_again(
    stop: Literal["cancel", "timeout"], depth: int, round_trip: bool
) -> None:
    starts: list[int] = []
    started = asyncio.Event()

    @function_tool(needs_approval=True)
    async def charge(amount: int) -> str:
        starts.append(amount)
        started.set()
        await asyncio.sleep(5)
        return "charged"

    parent = _build([charge], depth=depth, timeout=stop == "timeout")
    first = await Runner.run(parent, "go", run_config=CONFIG)
    assert [item.tool_name for item in first.interruptions] == ["charge"]
    state = await _approve_all(first.to_state())

    if stop == "cancel":
        streamed = Runner.run_streamed(parent, state, run_config=CONFIG)

        async def cancel_when_started() -> None:
            await started.wait()
            streamed.cancel("immediate")

        canceller = asyncio.create_task(cancel_when_started())
        async for _ in streamed.stream_events():
            pass
        await canceller
        next_state = streamed.to_state()
    else:
        # The default failure_error_function turns the timeout into tool output, so the
        # same approval used to come back from this very run.
        if round_trip:
            state = await RunState.from_json(parent, state.to_json())
        with pytest.raises(ModelBehaviorError, match="already executed"):
            await asyncio.wait_for(Runner.run(parent, state, run_config=CONFIG), 5)
        assert starts == [42]
        return

    assert starts == [42]
    next_state = await _maybe_round_trip(parent, next_state, round_trip)
    with pytest.raises(ModelBehaviorError, match="already executed"):
        await asyncio.wait_for(Runner.run(parent, next_state, run_config=CONFIG), 5)
    assert starts == [42]


@pytest.mark.parametrize("depth", [1, 2])
async def test_nested_approval_is_offered_again_when_child_failed_before_tool_started(
    depth: int,
) -> None:
    starts: list[int] = []
    fail_once = {"armed": False}

    async def enabled(_ctx: Any, _agent: Any) -> bool:
        if fail_once["armed"]:
            fail_once["armed"] = False
            raise RuntimeError("child failed before the tool started")
        return True

    @function_tool(needs_approval=True, is_enabled=enabled)
    async def charge(amount: int) -> str:
        starts.append(amount)
        return "charged"

    parent = _build([charge], depth=depth, timeout=False)
    first = await Runner.run(parent, "go", run_config=CONFIG)
    state = await _approve_all(first.to_state())
    fail_once["armed"] = True

    retried = await Runner.run(parent, state, run_config=CONFIG)
    assert [item.tool_name for item in retried.interruptions] == ["charge"]
    assert starts == []

    finished = await Runner.run(parent, await _approve_all(retried.to_state()), run_config=CONFIG)
    assert finished.interruptions == []
    assert finished.final_output == "done"
    assert starts == [42]
