from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from agents import SessionSettings, SQLiteSession
from agents.items import TResponseInputItem
from agents.run_internal.session_persistence import prepare_input_with_session


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _reasoning(n: int) -> dict[str, Any]:
    return {"type": "reasoning", "id": f"rs_{n}", "summary": []}


def _call(n: int) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{n}",
        "call_id": f"call_{n}",
        "name": "lookup",
        "arguments": "{}",
    }


def _output(n: int) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": f"call_{n}", "output": "ok"}


async def _prepared(
    history: list[dict[str, Any]], limit: int, session: SQLiteSession | None = None
) -> list[dict[str, Any]]:
    session = session or SQLiteSession("lookbehind")
    await session.add_items(cast(list[TResponseInputItem], history))
    prepared, _ = await prepare_input_with_session(
        "next", session, None, SessionSettings(limit=limit)
    )
    assert isinstance(prepared, list)
    return [cast(dict[str, Any], item) for item in prepared[:-1]]


async def test_pair_is_replayed_by_value_when_its_reasoning_was_cut() -> None:
    prepared = await _prepared([_user("q"), _reasoning(1), _call(1), _output(1)], limit=2)

    call = {key: value for key, value in _call(1).items() if key != "id"}
    assert prepared == [call, _output(1)]


async def test_pair_keeps_its_id_when_it_is_the_whole_history() -> None:
    prepared = await _prepared([_call(1), _output(1)], limit=2)

    assert prepared == [_call(1), _output(1)]


async def test_pair_keeps_its_id_when_no_reasoning_precedes_it() -> None:
    prepared = await _prepared([_user("q"), _call(1), _output(1)], limit=2)

    assert prepared == [_call(1), _output(1)]


async def test_parallel_calls_are_replayed_by_value_when_cut_inside_the_response() -> None:
    history = [_user("q"), _reasoning(1), _call(1), _call(2), _call(3)]
    history += [_output(1), _output(2), _output(3)]

    prepared = await _prepared(history, limit=5)

    # call_1 fell outside the window, so its output is dropped as before.
    assert [item.get("id") for item in prepared] == [None, None, None, None]
    assert [item["call_id"] for item in prepared] == ["call_2", "call_3", "call_2", "call_3"]


async def test_pair_keeps_its_id_when_the_store_returns_no_more_than_the_window() -> None:
    class CappedSession(SQLiteSession):
        async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
            return (await super().get_items(limit))[-2:]

    prepared = await _prepared(
        [_user("q"), _reasoning(1), _call(1), _output(1)], limit=2, session=CappedSession("capped")
    )

    assert prepared == [_call(1), _output(1)]


async def test_pair_keeps_its_id_when_the_evidence_read_fails() -> None:
    class FlakySession(SQLiteSession):
        reads = 0

        async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
            self.reads += 1
            if self.reads > 1:
                raise TimeoutError("store unavailable")
            return await super().get_items(limit)

    session = FlakySession("flaky")
    prepared = await _prepared(
        [_user("q"), _reasoning(1), _call(1), _output(1)], limit=2, session=session
    )

    assert session.reads == 2
    assert prepared == [_call(1), _output(1)]


async def test_cancellation_during_the_evidence_read_still_propagates() -> None:
    class CancelledSession(SQLiteSession):
        reads = 0

        async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
            self.reads += 1
            if self.reads > 1:
                raise asyncio.CancelledError()
            return await super().get_items(limit)

    session = CancelledSession("cancelled")
    with pytest.raises(asyncio.CancelledError):
        await _prepared([_user("q"), _reasoning(1), _call(1), _output(1)], limit=2, session=session)


async def test_pair_keeps_its_id_when_the_store_changed_between_the_two_reads() -> None:
    class GrowingSession(SQLiteSession):
        reads = 0

        async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
            self.reads += 1
            if self.reads == 2:
                await self.add_items([cast(TResponseInputItem, _user("late"))])
            return await super().get_items(limit)

    session = GrowingSession("growing")
    prepared = await _prepared(
        [_user("q"), _reasoning(1), _call(1), _output(1)], limit=2, session=session
    )

    assert session.reads == 2
    assert prepared == [_call(1), _output(1)]


@pytest.mark.parametrize(("calls", "repaired"), [(16, True), (17, False)])
async def test_lookbehind_reaches_sixteen_items_behind_the_window(
    calls: int, repaired: bool
) -> None:
    # The window starts at the last parallel call, so the reasoning item is `calls` items behind.
    history = [_user("q"), _reasoning(0)]
    history += [_call(n) for n in range(1, calls + 1)]
    history += [_output(n) for n in range(1, calls + 1)]

    prepared = await _prepared(history, limit=calls + 1)

    assert [item["call_id"] for item in prepared] == [f"call_{calls}", f"call_{calls}"]
    assert ("id" not in prepared[0]) is repaired


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (1, []),
        (3, ["rs_1", "fc_1", "call_1"]),
        (4, ["user", "rs_1", "fc_1", "call_1"]),
        (5, ["user", "rs_1", "fc_1", "call_1"]),
    ],
)
async def test_other_window_positions_are_unchanged(limit: int, expected: list[str]) -> None:
    history = [_user("q"), _reasoning(1), _call(1), _output(1)]

    prepared = await _prepared(history, limit=limit)

    assert [item.get("id") or item.get("call_id") or item.get("role") for item in prepared] == (
        expected
    )
