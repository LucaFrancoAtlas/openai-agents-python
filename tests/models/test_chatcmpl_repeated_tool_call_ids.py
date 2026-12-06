"""Acceptance tests for #6444: Chat Completions backends that repeat tool call IDs.

Each test drives the real ``OpenAIChatCompletionsModel`` and ``openai`` client against a
fake HTTP server, through ``Runner.run`` and ``Runner.run_streamed`` with a
``SQLiteSession``. Turns 1-3 ask for three cities, turn 4 asks for a summary, and the
tests read the request the SDK sends in turn 4.

The tests describe behaviour, not a mechanism:

- I1  every stored call/output pair reaches the next request
- I2  every sent output follows its own call and carries that call's output
- I3  every sent call stays in the turn of the question that caused it
- I4  an identical duplicate inside one model response runs once
- I5  if I1-I3 cannot be guaranteed, an error or warning appears before the request
- R   a replay of the same call from the same response is still collapsed to the
      latest value, so a corrected call does not appear twice

The backend may repeat the tool call ID only (``completion_ids="distinct"``), or the
tool call ID and the completion ``id`` (``completion_ids="repeated"``). In the second case
the request carries no information that separates the calls, so I5 is the only
requirement there.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from openai import AsyncOpenAI

from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    SQLiteSession,
    function_tool,
)
from agents.exceptions import AgentsException
from agents.items import TResponseInputItem
from agents.run_internal import items as run_items

try:  # openai 3.x ships its HTTP library as httpx2
    import httpx2 as httpx  # type: ignore[import-not-found, unused-ignore]
except ImportError:  # pragma: no cover - older openai
    import httpx  # type: ignore[no-redef, unused-ignore]

# The model talks to a fake HTTP server only (MockTransport), never to the network.
pytestmark = [pytest.mark.asyncio, pytest.mark.allow_call_model_methods]

CITIES = ["Rome", "Oslo", "Paris"]
WEATHER = {"Rome": "sunny", "Oslo": "snow", "Paris": "rain"}


class FakeChatServer:
    """Answers a city question with one tool call and anything else with text."""

    def __init__(
        self,
        *,
        call_ids: str,
        completion_ids: str,
        identical_arguments: bool,
        duplicate_in_one_response: bool = False,
    ) -> None:
        self.call_ids = call_ids
        self.completion_ids = completion_ids
        self.identical_arguments = identical_arguments
        self.duplicate_in_one_response = duplicate_in_one_response
        self.requests: list[dict[str, Any]] = []
        self.questions = 0
        # SDK warnings that name call_0, and how many had been logged when each request arrived.
        self.collision_warnings: list[logging.LogRecord] = []
        self.warnings_at_request: list[int] = []

    def _ids(self) -> tuple[str, str]:
        n = len(self.requests)
        call_id = f"call_{self.questions}" if self.call_ids == "unique" else self.call_ids
        completion_id = "chatcmpl-x" if self.completion_ids == "repeated" else f"chatcmpl-{n}"
        return call_id, completion_id

    def _message(self, body: dict[str, Any]) -> tuple[dict[str, Any], str]:
        last = body["messages"][-1]
        content = last.get("content") or ""
        city = next((c for c in CITIES if c in content), None) if last["role"] == "user" else None
        if city is None:
            return {"role": "assistant", "content": "ok"}, "stop"
        self.questions += 1
        call_id, _ = self._ids()
        argument_city = "Rome" if self.identical_arguments else city
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": "weather", "arguments": json.dumps({"city": argument_city})},
        }
        calls = [call, dict(call)] if self.duplicate_in_one_response else [call]
        return {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"

    def handler(self, request: Any) -> Any:
        body = json.loads(request.content)
        self.requests.append(body)
        self.warnings_at_request.append(len(self.collision_warnings))
        message, finish_reason = self._message(body)
        _, completion_id = self._ids()
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(self._sse(completion_id, message, finish_reason)).encode(),
        )

    @staticmethod
    def _sse(completion_id: str, message: dict[str, Any], finish_reason: str) -> Iterator[str]:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n"

        yield chunk({"role": "assistant"})
        if message.get("tool_calls"):
            for index, call in enumerate(message["tool_calls"]):
                yield chunk({"tool_calls": [{"index": index, **call}]})
        else:
            yield chunk({"content": message["content"]})
        yield chunk({}, finish_reason)
        yield "data: [DONE]\n\n"


EXECUTED: list[str] = []


@function_tool
def weather(city: str) -> str:
    EXECUTED.append(city)
    # Each execution returns a distinct result, so swapped outputs are detected even when
    # the arguments are identical.
    return f"{city}: {WEATHER[city]} #{len(EXECUTED)}"


async def _run(agent: Agent[Any], text: str, session: SQLiteSession, streamed: bool) -> None:
    if streamed:
        result = Runner.run_streamed(agent, text, session=session)
        async for _ in result.stream_events():
            pass
    else:
        await Runner.run(agent, text, session=session)


async def _conversation(
    server: FakeChatServer, tmp_path: Path, streamed: bool
) -> tuple[list[dict[str, Any]], list[TResponseInputItem]]:
    """Runs the four turns and returns the turn-4 messages and the stored items."""
    EXECUTED.clear()

    class CollisionWarnings(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING and "call_0" in record.getMessage():
                server.collision_warnings.append(record)

    handler = CollisionWarnings()
    sdk_logger = logging.getLogger("openai.agents")
    sdk_logger.addHandler(handler)
    client = AsyncOpenAI(
        api_key="test",
        base_url="http://fake/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(server.handler)),
    )
    model = OpenAIChatCompletionsModel(model="m", openai_client=client)
    agent = Agent(name="a", tools=[weather], model=model)
    session = SQLiteSession("s", tmp_path / "s.db")
    try:
        for city in CITIES:
            await _run(agent, f"weather {city}?", session, streamed)
        await _run(agent, "summarize", session, streamed)
        return server.requests[-1]["messages"], await session.get_items()
    finally:
        sdk_logger.removeHandler(handler)
        session.close()


def _turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Splits the sent messages at each user message (turn 4 is the last group)."""
    turns: list[list[dict[str, Any]]] = []
    for message in messages:
        if message["role"] == "user":
            turns.append([])
        turns[-1].append(message)
    return turns


def _sent_pairs(messages: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    """(turn index, call arguments, output) for each sent output, paired with the call
    that precedes it in the same turn under the same ID (I2)."""
    pairs: list[tuple[int, str, str]] = []
    for turn_index, turn in enumerate(_turns(messages)):
        open_calls: dict[str, str] = {}
        for message in turn:
            for call in message.get("tool_calls") or []:
                open_calls[call["id"]] = call["function"]["arguments"]
            if message["role"] == "tool":
                arguments = open_calls.pop(message["tool_call_id"], None)
                assert arguments is not None, (
                    "I2/I3: output sent without its call earlier in its turn"
                )
                pairs.append((turn_index, arguments, message["content"]))
    return pairs


def _expected_pairs(identical_arguments: bool) -> list[tuple[int, str, str]]:
    expected = []
    for turn, city in enumerate(CITIES):
        argument_city = "Rome" if identical_arguments else city
        expected.append(
            (
                turn,
                json.dumps({"city": argument_city}),
                f"{argument_city}: {WEATHER[argument_city]} #{turn + 1}",
            )
        )
    return expected


def _stored_pairs(stored: list[TResponseInputItem]) -> list[tuple[str, str]]:
    """(call arguments, output) for each stored call, paired with the next stored output
    that carries the same call ID."""
    pairs: list[tuple[str, str]] = []
    pending: list[tuple[str, str]] = []
    for raw in stored:
        item = cast(dict[str, Any], raw)
        if item.get("type") == "function_call":
            pending.append((item["call_id"], item["arguments"]))
        elif item.get("type") == "function_call_output":
            call_id, arguments = pending.pop(0)
            assert item["call_id"] == call_id, "a stored output follows another call's ID"
            pairs.append((arguments, item["output"]))
    assert not pending, "a stored call has no stored output"
    return pairs


# "call_0": a gateway that numbers calls per response; "0": a shape reported for
# Gemini's OpenAI-compatible endpoint. Each one repeats on every turn. (An empty ID is
# already rejected with ModelBehaviorError before the tool runs, so it is not silent.)
@pytest.mark.parametrize("call_ids", ["unique", "call_0", "0"], ids=["unique", "call_0", "zero"])
@pytest.mark.parametrize("identical_arguments", [False, True], ids=["different", "identical"])
@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
async def test_every_stored_pair_reaches_the_next_request_under_its_question(
    call_ids: str, identical_arguments: bool, streamed: bool, tmp_path: Path
) -> None:
    """I1-I3 when the backend repeats the tool call ID but not the completion ID."""
    server = FakeChatServer(
        call_ids=call_ids, completion_ids="distinct", identical_arguments=identical_arguments
    )
    sent, stored = await _conversation(server, tmp_path, streamed)

    # Precondition: each question ran the tool once and the session stored all three pairs.
    expected = _expected_pairs(identical_arguments)
    assert len(EXECUTED) == 3
    assert _stored_pairs(stored) == [(arguments, output) for _, arguments, output in expected]

    assert _sent_pairs(sent) == expected


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
async def test_indistinguishable_calls_are_kept_or_reported(streamed: bool, tmp_path: Path) -> None:
    """I5 when the backend repeats the tool call ID and the completion ID.

    Accepted: all pairs reach the request, or an SDK error is raised before the turn-4
    request is sent, or an SDK warning naming the colliding call ID was logged before the
    turn-4 request arrived at the server. A warning logged only afterwards does not count.
    """
    server = FakeChatServer(call_ids="call_0", completion_ids="repeated", identical_arguments=False)
    try:
        sent, stored = await _conversation(server, tmp_path, streamed)
    except AgentsException:
        # Three questions take two requests each; turn 4 must not have been sent.
        assert len(server.requests) == 6
        return

    assert _stored_pairs(stored) == [(a, o) for _, a, o in _expected_pairs(False)]
    assert len(server.requests) == 7
    if server.warnings_at_request[-1] > 0:
        return
    assert _sent_pairs(sent) == _expected_pairs(False)


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
async def test_identical_duplicate_in_one_response_runs_once(
    streamed: bool, tmp_path: Path
) -> None:
    """I4: the current, intended replay protection inside one model response."""
    server = FakeChatServer(
        call_ids="call_0",
        completion_ids="distinct",
        identical_arguments=False,
        duplicate_in_one_response=True,
    )
    await _conversation(server, tmp_path, streamed)

    assert EXECUTED == CITIES


def _call(arguments: str, response_id: str | None) -> dict[str, Any]:
    call: dict[str, Any] = {
        "type": "function_call",
        "call_id": "call_0",
        "name": "weather",
        "arguments": arguments,
    }
    if response_id is not None:
        call["provider_data"] = {"model": "m", "response_id": response_id}
    return call


def _output(text: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": "call_0", "output": text}


@pytest.mark.parametrize(
    ("first_origin", "second_origin"),
    [(None, None), ("chatcmpl-1", "chatcmpl-1"), ("chatcmpl-1", None), (None, "chatcmpl-1")],
    ids=["no-origin", "same-origin", "origin-then-none", "none-then-origin"],
)
def test_replay_of_the_same_call_is_collapsed_to_the_latest_value(
    first_origin: str | None, second_origin: str | None
) -> None:
    """R: a call replayed with a corrected value, from the same response, without any
    recorded origin, or in a history that mixes both, keeps only its latest call and
    latest output, as on main."""
    user = {"role": "user", "content": "q"}
    items = [
        user,
        _call('{"city": "Rome"}', first_origin),
        _output("old"),
        _call('{"city": "Oslo"}', second_origin),
        _output("new"),
    ]

    result = run_items.deduplicate_input_items_preferring_latest(cast(Any, items))

    assert result == [user, items[3], items[4]]
