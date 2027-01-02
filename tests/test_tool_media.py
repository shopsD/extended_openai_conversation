"""Result-scoped media survives duplicate provider IDs and history rebuilds."""

import asyncio
import base64
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.extended_openai_conversation.context_management.compaction import (
    _intra_turn_reduction,
)
from custom_components.extended_openai_conversation.entity import (
    ExtendedOpenAIBaseLLMEntity,
    MCPAgentContext,
    _convert_content_to_param,
    _extract_mcp_media_content,
    _make_tool_result_content,
    _RequestTokenUsage,
    _tool_result_data,
)
from custom_components.extended_openai_conversation.runtime import OpenAIServiceRuntime
from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm


def _mcp_result(label, kind):
    content = [{"type": "text", "text": label}]
    if kind != "text":
        content.append(
            {
                "type": kind,
                "mimeType": "image/png" if kind == "image" else "audio/wav",
                "data": base64.b64encode(label.encode()).decode(),
            }
        )
    return {"content": content, "is_error": False}


def _native_parts(messages):
    return [
        part
        for message in messages
        if message["role"] == "user" and isinstance(message.get("content"), list)
        for part in message["content"]
        if part["type"] != "text"
    ]


def test_result_media_survives_moves_replacement_and_removal():
    """Stable IDs bind media after history moves or replaces a result object."""
    media_by_id = {}
    results = []
    parts = []
    for label, kind in (("first", "image"), ("second", "audio"), ("third", "text")):
        data, media = _extract_mcp_media_content(_mcp_result(label, kind))
        result = _make_tool_result_content("agent", label, "mcp", {"result": data})
        results.append(result)
        parts.append(media)
        if media:
            media_by_id[result.tool_call_id] = media

    # Compaction can move a retained object to a position previously occupied by
    # another result, or remove its neighbour entirely.
    contents = [results[2], results[1]]
    assert (
        _native_parts(_convert_content_to_param(contents, tool_media_parts=media_by_id))
        == parts[1]
    )

    replacement = _make_tool_result_content(
        "agent", "second", "mcp", {"result": "page"}
    )
    contents[1] = replacement
    assert (
        _native_parts(_convert_content_to_param(contents, tool_media_parts=media_by_id))
        == parts[1]
    )
    assert (
        _native_parts(
            _convert_content_to_param([results[2]], tool_media_parts=media_by_id)
        )
        == []
    )


async def test_intra_turn_compaction_keeps_only_retained_result_media():
    """Actual intra-turn reduction moves the newest result without losing its media."""
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.entity_id = "conversation.test"
    entity.subentry = MagicMock(data={"context_truncate_strategy": ["compact"]})
    entity._compaction_max_tokens = MagicMock(return_value=500)
    entity._summarize_compaction_groups = AsyncMock(
        return_value=("Summary", "Earlier capture")
    )
    chat_log = MagicMock()
    chat_log.content = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Capture both sources."),
    ]
    media_by_id = {}
    results = []
    for label, kind in (("first", "image"), ("second", "audio")):
        chat_log.content.append(
            conversation.AssistantContent(
                agent_id=entity.entity_id,
                tool_calls=[
                    llm.ToolInput(
                        id=label, tool_name="mcp", tool_args={}, external=True
                    )
                ],
            )
        )
        data, media = _extract_mcp_media_content(_mcp_result(label, kind))
        result = _make_tool_result_content(
            entity.entity_id, label, "mcp", {"result": data}
        )
        media_by_id[result.tool_call_id] = media
        results.append(result)
        chat_log.content.append(result)

    assert await entity._reduce_intra_turn_history(
        chat_log, _RequestTokenUsage(prompt_tokens=10000)
    )
    assert any(content is results[1] for content in chat_log.content)
    assert not any(content is results[0] for content in chat_log.content)
    assert (
        _native_parts(
            _convert_content_to_param(chat_log.content, tool_media_parts=media_by_id)
        )
        == media_by_id[results[1].tool_call_id]
    )


@pytest.mark.parametrize("results_returned", [1, 2])
def test_legacy_duplicate_ids_do_not_make_incomplete_exchange_compactable(
    results_returned,
):
    """Legacy history needs one result per invocation, not just matching ID sets."""
    contents = [
        conversation.UserContent(content="Capture sources."),
        conversation.AssistantContent(
            agent_id="agent",
            tool_calls=[
                llm.ToolInput(id="legacy", tool_name="mcp", tool_args={}, external=True)
                for _ in range(2)
            ],
        ),
        *[
            _make_tool_result_content("agent", "legacy", "mcp", {})
            for _ in range(results_returned)
        ],
        conversation.AssistantContent(
            agent_id="agent",
            tool_calls=[
                llm.ToolInput(id="latest", tool_name="mcp", tool_args={}, external=True)
            ],
        ),
        _make_tool_result_content("agent", "latest", "mcp", {}),
    ]
    reduction = _intra_turn_reduction(contents)
    assert (reduction is not None) == (results_returned == 2)


def _provider_stream(calls, call_id, *, arguments=None):
    """Build a provider stream; None deliberately models an omitted call ID."""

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
                                    name="mcp",
                                    arguments=json.dumps(
                                        {"sample": sample, **(arguments or {})}
                                    ),
                                ),
                                extra_content={"source": sample},
                            )
                            for index, sample in enumerate(calls)
                        ],
                    ),
                )
            ],
            usage=None,
        )

    return chunks()


def _media_chat(hass, options):
    """Use HA's real chat log with only endpoint/function responses mocked."""
    entity = ExtendedOpenAIBaseLLMEntity.__new__(ExtendedOpenAIBaseLLMEntity)
    entity.hass = hass
    entity.entity_id = "conversation.test"
    entity.entry = MagicMock(entry_id="entry", data={})
    entity.entry.runtime_data = OpenAIServiceRuntime(MagicMock())
    entity.subentry = MagicMock(subentry_id="agent", data=options)
    entity._unsupported_params = {}
    entity._async_recall_embedding_memories = AsyncMock(return_value=([], []))
    entity._truncate_message_history = AsyncMock(return_value=False)
    hass.async_create_task.side_effect = lambda target, **kwargs: (
        asyncio.get_running_loop().create_task(target)
    )
    return entity, conversation.ChatLog(hass, "conversation")


@pytest.mark.parametrize("final_kind", ["answer", "literal", "structured", "mixed"])
async def test_tool_limit_requests_a_final_answer_and_enforces_parallel_calls(
    hass, final_kind
):
    """Extra calls never run, even if a provider ignores tool_choice none."""
    entity, chat_log = _media_chat(
        hass,
        {
            "max_function_calls_per_conversation": 1,
            "tool_call_limit_grace": 0,
            "context_threshold": 30000,
            "max_tokens": 500,
        },
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Run the tools."),
    ]
    requests = []

    async def literal_stream():
        for part in ("<tool_", "call><function=test>", "</function></tool_call>"):
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(content=part, tool_calls=None),
                    )
                ],
                usage=None,
            )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(content=None, tool_calls=None),
                )
            ],
            usage=None,
        )

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs))
        if len(requests) == 1:
            return _provider_stream([0, 1], "first")
        if final_kind == "literal":
            return literal_stream()
        if final_kind == "mixed":

            async def mixed_stream():
                async for chunk in _provider_stream([2], "second"):
                    chunk.choices[0].delta.content = "I will call a tool."
                    yield chunk

            return mixed_stream()
        return _provider_stream([2] if final_kind == "structured" else [], "second")

    function = MagicMock(execute=AsyncMock(return_value=_mcp_result("ok", "text")))
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.async_get_tool_limit_fallback",
            new=AsyncMock(return_value="Tool limit reached."),
        ),
    ):
        await entity._async_handle_chat_log(
            chat_log, [tool], [], mcp_context=MCPAgentContext()
        )

    assert function.execute.await_count == 1
    assert len(requests) == 2
    assert requests[1]["tool_choice"] == "none"
    assert "tool-call limit" in requests[1]["messages"][-1]["content"]
    results = [
        content
        for content in chat_log.content
        if isinstance(content, conversation.ToolResultContent)
    ]
    assert len(results) == 2
    assert _tool_result_data(results[1])["error"]["code"] == "tool_call_limit_reached"
    answer = chat_log.content[-1]
    assert isinstance(answer, conversation.AssistantContent)
    expected = {
        "answer": "Done",
        "literal": "Tool limit reached.",
        "structured": "Tool limit reached.",
        "mixed": "I will call a tool.\n\nTool limit reached.",
    }
    assert answer.content == expected[final_kind]
    assert not answer.tool_calls


@pytest.mark.parametrize(
    "soft_limit,executed,request_count", [(-1, 0, 1), (0, 0, 1), (25, 25, 26)]
)
async def test_soft_limit_controls_calls_without_an_internal_round_limit(
    hass, soft_limit, executed, request_count
):
    """Legacy negative values block tools and a limit above 20 is honoured."""
    entity, chat_log = _media_chat(
        hass,
        {
            "max_function_calls_per_conversation": soft_limit,
            "tool_call_limit_grace": 0,
            "context_threshold": 30000,
            "max_tokens": 500,
        },
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Run the tools."),
    ]
    requests = []

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs))
        return _provider_stream([len(requests)], str(len(requests)))

    function = MagicMock(execute=AsyncMock(return_value=_mcp_result("ok", "text")))
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.async_get_tool_limit_fallback",
            new=AsyncMock(return_value="Tool limit reached."),
        ),
    ):
        await entity._async_handle_chat_log(
            chat_log, [tool], [], mcp_context=MCPAgentContext()
        )

    assert len(requests) == request_count
    assert requests[-1]["tool_choice"] == "none"
    assert function.execute.await_count == executed
    assert chat_log.content[-1].content == "Tool limit reached."


@pytest.mark.parametrize("structured", [False, True])
async def test_zero_tool_limit_blocks_first_request_tool_calls(hass, structured):
    """A zero limit never executes a structured call from the first response."""
    entity, chat_log = _media_chat(
        hass,
        {
            "max_function_calls_per_conversation": 0,
            "tool_call_limit_grace": 0,
            "context_threshold": 30000,
        },
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Run the tool."),
    ]
    function = MagicMock(execute=AsyncMock())
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            new=AsyncMock(return_value=_provider_stream([0], "call")),
        ) as complete,
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.async_get_tool_limit_fallback",
            new=AsyncMock(return_value="Tool limit reached."),
        ),
        patch(
            "custom_components.extended_openai_conversation.entity._format_structured_output",
            return_value={"type": "object"},
        ),
    ):
        if structured:
            with pytest.raises(HomeAssistantError, match="Tool limit reached"):
                await entity._async_handle_chat_log(
                    chat_log,
                    [tool],
                    [],
                    structure_name="result",
                    structure=MagicMock(),
                    mcp_context=MCPAgentContext(),
                )
        else:
            await entity._async_handle_chat_log(
                chat_log, [tool], [], mcp_context=MCPAgentContext()
            )

    assert complete.await_args.kwargs["tool_choice"] == "none"
    function.execute.assert_not_awaited()
    if not structured:
        assert chat_log.content[-1].content == "Tool limit reached."


@pytest.mark.parametrize(
    "grace,attempts,expect_answer",
    [(0, 1, False), (1, 1, True), (2, 2, True), (1, 2, False)],
)
async def test_tool_limit_grace_rejects_calls_and_allows_final_answer(
    hass, grace, attempts, expect_answer
):
    """Grace permits rejected attempts, never additional tool executions."""
    entity, chat_log = _media_chat(
        hass,
        {
            "max_function_calls_per_conversation": 1,
            "tool_call_limit_grace": grace,
            "context_threshold": 30000,
            "max_tokens": 500,
        },
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Run the tool."),
    ]
    requests = []

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs))
        request_number = len(requests)
        calls = [request_number] if request_number <= attempts + 1 else []
        return _provider_stream(calls, str(request_number))

    function = MagicMock(execute=AsyncMock(return_value=_mcp_result("ok", "text")))
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.async_get_tool_limit_fallback",
            new=AsyncMock(return_value="Tool limit reached."),
        ),
    ):
        await entity._async_handle_chat_log(
            chat_log, [tool], [], mcp_context=MCPAgentContext()
        )

    assert function.execute.await_count == 1
    assert all(request["tool_choice"] == "none" for request in requests[1:])
    assert chat_log.content[-1].content == (
        "Done" if expect_answer else "Tool limit reached."
    )
    rejected = [
        content
        for content in chat_log.content
        if isinstance(content, conversation.ToolResultContent)
        and _tool_result_data(content).get("error", {}).get("code")
        == "tool_call_limit_reached"
    ]
    assert len(rejected) == min(grace, attempts)


async def test_literal_tool_call_uses_grace_without_leaking_markup(hass):
    """A provider emitting literal tool syntax can still return a final answer."""
    entity, chat_log = _media_chat(
        hass,
        {"max_function_calls_per_conversation": 0, "tool_call_limit_grace": 1},
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Run the tool."),
    ]
    requests = []

    async def literal_stream():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(
                        content="<tool_call>test</tool_call>", tool_calls=None
                    ),
                )
            ],
            usage=None,
        )

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs))
        return literal_stream() if len(requests) == 1 else _provider_stream([], "done")

    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with patch(
        "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
        side_effect=complete,
    ):
        await entity._async_handle_chat_log(
            chat_log, [tool], [], mcp_context=MCPAgentContext()
        )

    assert len(requests) == 2
    assert chat_log.content[-1].content == "Done"
    assert all("<tool_call>" not in str(content) for content in chat_log.content)



@pytest.mark.parametrize("same_result", [False, True])
async def test_reasoning_loop_compares_intervening_tool_results(hass, same_result):
    """Identical reasoning only repeats a cycle when tool exchanges also match."""
    entity, chat_log = _media_chat(
        hass,
        {
            "reasoning_loop_detection": True,
            "reasoning_loop_repetitions": 3,
            "activity_history_turns": 3,
            "context_threshold": 30000,
        },
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Inspect the page."),
    ]
    requests = []

    async def response(request_number):
        if request_number <= 3:
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            reasoning_content="Inspect the same result carefully. " * 5,
                            content=None,
                            tool_calls=None,
                        ),
                    )
                ],
                usage=None,
            )
        async for chunk in _provider_stream(
            [0] if request_number <= 3 else [], str(request_number)
        ):
            yield chunk

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs))
        return response(len(requests))

    function = MagicMock(execute=AsyncMock())
    function.execute.side_effect = [
        _mcp_result("same" if same_result else str(i), "text") for i in range(3)
    ]
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.async_get_reasoning_loop_message",
            new=AsyncMock(return_value="Reasoning loop detected."),
        ),
        entity._track_turn(chat_log),
    ):
        await entity._async_handle_chat_log(
            chat_log, [tool], [], mcp_context=MCPAgentContext()
        )

    assert len(requests) == (3 if same_result else 4)
    assert function.execute.await_count == 3
    assert chat_log.content[-1].content == (
        "Reasoning loop detected." if same_result else "Done"
    )
    history = entity.entry.runtime_data.activities.agent("agent").history
    assert history[-1]["outcome"] == ("reasoning_loop" if same_result else "completed")


@pytest.mark.parametrize("call_id", ["repeated", None])
@pytest.mark.parametrize("same_batch", [False, True])
@pytest.mark.parametrize(
    "kinds",
    [("image", "image"), ("image", "audio"), ("image", "text"), ("text", "image")],
)
@pytest.mark.parametrize("shorten_ids", [False, True])
@pytest.mark.parametrize("paginate", [False, True])
async def test_chat_loop_media_is_bound_to_each_result(
    hass, call_id, same_batch, kinds, shorten_ids, paginate
):
    """Real extraction and streaming keep media isolated across calls and rebuilds."""
    entity, chat_log = _media_chat(
        hass,
        {
            "shorten_tool_call_id": shorten_ids,
            "tool_result_pagination": paginate,
            "tool_result_page_tokens": 1000,
            "context_threshold": 30000,
            "max_tokens": 500,
        },
    )
    # Old text-only history must never acquire media from a new matching ID.
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        _make_tool_result_content(
            "agent", call_id or "", "mcp", {"result": "old text"}
        ),
        conversation.UserContent(content="Capture both sources."),
    ]
    batches = []
    requests = []

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs["messages"]))
        return _provider_stream(batches.pop(0), call_id)

    returned = []

    async def execute(hass, config, arguments, *args):
        index = arguments["sample"]
        result = _mcp_result(str(index), kinds[index])
        # Force pagination to replace each history result object, including on
        # the rebuild before the final (text-only) response.
        if paginate:
            result["content"][0]["text"] += " large report" * 1500
        returned.append(result)
        return result

    function = MagicMock(execute=AsyncMock(side_effect=execute))
    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=function,
        ),
    ):
        for turn in range(2):
            if turn:
                chat_log.async_add_user_content(
                    conversation.UserContent(content="Capture again.")
                )
            batches[:] = [[0, 1], []] if same_batch else [[0], [1], []]
            requests.clear()
            returned.clear()
            await entity._async_handle_chat_log(
                chat_log, [tool], [], mcp_context=MCPAgentContext()
            )

            expected = [
                part
                for result in returned
                for part in _extract_mcp_media_content(result)[1]
            ]
            assert len(requests) == (2 if same_batch else 3)
            assert _native_parts(requests[0]) == []
            if not same_batch:
                assert (
                    _native_parts(requests[1])
                    == _extract_mcp_media_content(returned[0])[1]
                )
            assert _native_parts(requests[-1]) == expected
            calls = [
                call
                for content in chat_log.content
                if isinstance(content, conversation.AssistantContent)
                for call in content.tool_calls or []
            ]
            assert len({call.id for call in calls}) == len(calls)
            assert all(call.id and call.id != (call_id or "") for call in calls)
            results = [
                content
                for content in chat_log.content
                if isinstance(content, conversation.ToolResultContent)
            ]
            assert [call.id for call in calls] == [
                content.tool_call_id for content in results[1:]
            ]
            for content in chat_log.content:
                if (
                    isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                ):
                    assert content.native["tool_call_extra_content_by_id"] == {
                        call.id: {"source": call.tool_args["sample"]}
                        for call in content.tool_calls
                    }
            # New media never reaches the old orphan result or earlier turns.
            assert _native_parts(_convert_content_to_param(chat_log.content)) == []


@pytest.mark.parametrize("compaction", ["normal", "intra", "failed"])
async def test_media_is_pruned_only_after_successful_compaction(hass, compaction):
    """Drop removed media, retain current media, and never release reserved IDs."""
    entity, chat_log = _media_chat(
        hass,
        {
            "context_truncate_strategy": ["compact"],
            "context_threshold": 3000,
            "max_tokens": 100,
            "tool_result_pagination": False,
        },
    )
    entity._compaction_max_tokens = MagicMock(return_value=500)
    entity._summarize_compaction_groups = AsyncMock(
        return_value=("Summary", "Earlier captures")
    )
    chat_log.content[:] = [
        conversation.SystemContent(content="Help the user."),
        conversation.UserContent(content="Capture the sources."),
    ]

    async def reduce_old_history(*args, **kwargs):
        # Simulate a successful normal reduction; the intra case below uses the
        # real intra-turn reduction with the same retained results.
        latest_call_index = next(
            index
            for index, content in enumerate(chat_log.content)
            if isinstance(content, conversation.AssistantContent)
            and content.tool_calls
            and content.tool_calls[0].tool_args["sample"] == 5
        )
        chat_log.content[2:latest_call_index] = [
            conversation.AssistantContent(
                agent_id=entity.entity_id, content="Earlier captures"
            )
        ]
        return True

    if compaction == "normal":
        entity._truncate_message_history = AsyncMock(side_effect=reduce_old_history)
    elif compaction == "failed":
        entity._reduce_intra_turn_history = AsyncMock(return_value=False)

    async def execute(hass, config, arguments, *args):
        sample = arguments["sample"]
        result = _mcp_result(
            str(sample), "image" if sample < 5 else "audio" if sample == 5 else "text"
        )
        if sample < 5:
            result["content"][0]["text"] += "padding " * 100
        return result

    batches = [
        ([0, 1, 2, 3, 4], {}),
        ([5], {"note": "argument" * 1000}),
        ([6], {}),
        ([], {}),
    ]
    requests = []

    async def complete(*args, **kwargs):
        requests.append(deepcopy(kwargs["messages"]))
        calls, arguments = batches.pop(0)
        return _provider_stream(calls, "reused", arguments=arguments)

    observed_bindings = []

    def convert(*args, **kwargs):
        observed_bindings.append(set(args[3]))
        return _convert_content_to_param(*args, **kwargs)

    tool = {
        "spec": {"name": "mcp", "parameters": {"type": "object"}},
        "function": {"type": "mcp"},
    }
    with (
        patch(
            "custom_components.extended_openai_conversation.entity.async_create_chat_completion",
            side_effect=complete,
        ),
        patch(
            "custom_components.extended_openai_conversation.entity.get_function",
            return_value=MagicMock(execute=AsyncMock(side_effect=execute)),
        ),
        patch(
            "custom_components.extended_openai_conversation.entity._convert_content_to_param",
            side_effect=convert,
        ),
    ):
        if compaction == "failed":
            with pytest.raises(
                HomeAssistantError, match="exceed the configured context threshold"
            ):
                await entity._async_handle_chat_log(
                    chat_log, [tool], [], mcp_context=MCPAgentContext()
                )
        else:
            await entity._async_handle_chat_log(
                chat_log, [tool], [], mcp_context=MCPAgentContext()
            )

    assert observed_bindings[0] == set()
    assert len(observed_bindings[1]) == 5
    assert len(observed_bindings[2]) == 6
    if compaction == "failed":
        assert len(observed_bindings) == 3  # No pruning or rebuild on failure.
        return
    calls = [
        call
        for content in chat_log.content
        if isinstance(content, conversation.AssistantContent)
        for call in content.tool_calls or []
    ]
    retained_id = next(call.id for call in calls if call.tool_args["sample"] == 5)
    assert all(keys == {retained_id} for keys in observed_bindings[3:])
    assert all(call.id != "reused" for call in calls)  # Still reserved after removal.
    assert (
        _native_parts(requests[-1])
        == _extract_mcp_media_content(_mcp_result("5", "audio"))[1]
    )
