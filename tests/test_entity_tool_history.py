"""Regression tests for interrupted and failed custom tool calls."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.extended_openai_conversation import entity
from homeassistant.components import conversation
from homeassistant.exceptions import ServiceNotFound
from tests.test_tool_media import _media_chat


def assert_valid_messages(content) -> None:
    """Every tool call must be answered before the next conversation turn."""
    pending = set()
    for message in entity._convert_content_to_param(content):
        if message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
            pending = {call["id"] for call in message.get("tool_calls", [])}
    assert not pending


def provider_response(calls):
    """Return one streamed response containing the given tool calls."""

    async def chunks():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls" if calls else "stop",
                    delta=SimpleNamespace(
                        content=None if calls else "Done",
                        tool_calls=[
                            SimpleNamespace(
                                index=index,
                                id=call_id,
                                function=SimpleNamespace(
                                    name=name, arguments=json.dumps({})
                                ),
                            )
                            for index, (call_id, name) in enumerate(calls)
                        ],
                    ),
                )
            ],
            usage=None,
        )

    return chunks()


async def handle_log(hass, calls, execute):
    instance, chat_log = _media_chat(hass, {"context_threshold": 30000})
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Run the tools."),
    ]
    instance._execute_function_tool = execute
    requests = []

    async def create(*args, **kwargs):
        requests.append(kwargs["messages"])
        return provider_response(calls if len(requests) == 1 else [])

    tool = {
        "spec": {"name": "execute_services", "parameters": {"type": "object"}},
        "function": {"type": "native"},
    }
    with patch.object(entity, "async_create_chat_completion", side_effect=create):
        await instance._async_handle_chat_log(
            chat_log, [tool], [], mcp_context=entity.MCPAgentContext()
        )
    return chat_log, requests


@pytest.mark.asyncio
async def test_failed_service_answers_all_calls(hass) -> None:
    execute = AsyncMock(side_effect=ServiceNotFound("cover", "close"))
    message = "Action cover.close not found"
    with patch.object(ServiceNotFound, "__str__", return_value=message):
        log, requests = await handle_log(
            hass, [("a", "execute_services"), ("b", "execute_services")], execute
        )
    assert execute.await_count == 2
    assert len(requests) == 2
    results = [
        item for item in log.content if isinstance(item, conversation.ToolResultContent)
    ]
    assert [entity._tool_result_data(item)["error"]["code"] for item in results] == [
        "service_not_found",
        "service_not_found",
    ]
    assert [entity._tool_result_data(item)["error"]["reason"] for item in results] == [
        message,
        message,
    ]
    assert_valid_messages(log.content)


@pytest.mark.asyncio
async def test_unknown_tool_gets_error_result(hass) -> None:
    execute = AsyncMock()
    log, _ = await handle_log(hass, [("a", "unknown_tool")], execute)
    execute.assert_not_awaited()
    result = next(
        item for item in log.content if isinstance(item, conversation.ToolResultContent)
    )
    assert entity._tool_result_data(result)["error"]["code"] == "function_not_found"
    assert_valid_messages(log.content)


@pytest.mark.asyncio
async def test_successful_result_is_preserved(hass) -> None:
    result = entity._make_tool_result_content(
        "conversation.test", "a", "execute_services", {"result": "ok"}
    )
    log, _ = await handle_log(
        hass, [("a", "execute_services")], AsyncMock(return_value=(result, [], True))
    )
    assert any(item is result for item in log.content)
    assert_valid_messages(log.content)


@pytest.mark.asyncio
async def test_cancellation_propagates(hass) -> None:
    with pytest.raises(asyncio.CancelledError):
        await handle_log(
            hass,
            [("a", "execute_services")],
            AsyncMock(side_effect=asyncio.CancelledError),
        )
