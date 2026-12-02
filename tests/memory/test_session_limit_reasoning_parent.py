from __future__ import annotations

from typing import Any, cast

from openai.types.responses import ResponseReasoningItem

from agents import Agent, Runner, SessionSettings, SQLiteSession, function_tool
from agents.items import TResponseInputItem
from agents.run_internal.session_persistence import prepare_input_with_session
from agents.testing import ScriptedModel, assistant_message, function_call


@function_tool
def lookup() -> str:
    return "ok"


def _reasoning() -> ResponseReasoningItem:
    return ResponseReasoningItem(id="rs_1", summary=[], type="reasoning")


async def _run(session: SQLiteSession, steps: list[list[Any]], run_input: Any) -> None:
    agent = Agent(name="test", model=ScriptedModel(steps), tools=[lookup])
    await Runner.run(agent, run_input, session=session)


async def _sent_call(session: SQLiteSession) -> dict[str, Any]:
    prepared, _ = await prepare_input_with_session("next", session, None, SessionSettings(limit=3))
    assert isinstance(prepared, list)
    assert [item.get("type") or item.get("role") for item in prepared] == [
        "function_call",
        "function_call_output",
        "message",
        "user",
    ]
    return cast(dict[str, Any], prepared[0])


async def test_call_is_replayed_by_value_when_its_own_reasoning_was_cut() -> None:
    session = SQLiteSession("same-response")
    call = function_call("lookup", {}, call_id="call_1", item_id="fc_1")
    await _run(session, [[_reasoning(), call], [assistant_message("done", item_id="msg_2")]], "q")

    sent = await _sent_call(session)

    assert "id" not in sent
    assert sent["call_id"] == "call_1"
    assert "_agents_reasoning_item_id" not in sent


async def test_call_keeps_its_id_when_the_cut_reasoning_came_from_another_response() -> None:
    session = SQLiteSession("separate-responses")
    call = function_call("lookup", {}, call_id="call_1", item_id="fc_1")
    await _run(session, [[_reasoning()]], "q")
    await _run(session, [[call], [assistant_message("done", item_id="msg_2")]], [])

    sent = await _sent_call(session)

    assert sent["id"] == "fc_1"


async def test_call_keeps_its_id_when_no_reasoning_parent_was_recorded() -> None:
    session = SQLiteSession("older-history")
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "done", "annotations": []}],
        },
    ]
    await session.add_items(cast(list[TResponseInputItem], history))

    sent = await _sent_call(session)

    assert sent["id"] == "fc_1"
