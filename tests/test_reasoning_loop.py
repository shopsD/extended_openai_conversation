"""Tests for exact reasoning-loop detection."""

from custom_components.extended_openai_conversation.reasoning_loop import (
    MAX_EVENT_CHARS,
    MAX_PASSAGE_CHARS,
    ReasoningLoopDetector,
    has_repeated_event_cycle,
    serialize_event,
)


def test_response_cycle_compares_intervening_tool_events():
    reason = "I should inspect the same result again. " * 4
    cycle = [("reasoning", reason), ("content", ""), ("tools", "same result")]
    assert has_repeated_event_cycle(cycle * 3, 3)
    changed = cycle * 2 + [
        ("reasoning", reason),
        ("content", ""),
        ("tools", "new result"),
    ]
    assert not has_repeated_event_cycle(changed, 3)


def test_truncated_responses_do_not_match_as_whole_events():
    detector = ReasoningLoopDetector(repetitions=3)
    for _ in range(3):
        detector.start_response()
        detector.add_reasoning("a" * (MAX_PASSAGE_CHARS * 3 + 513))
        detector.finish_response()
        detector.add_event("tools", "same result")
    assert not has_repeated_event_cycle(detector.events, 3)


def test_serialized_events_do_not_compare_truncated_or_unsupported_values():
    assert serialize_event({"b": 2, "a": 1}) == serialize_event({"a": 1, "b": 2})
    assert serialize_event({"large": "a" * (MAX_EVENT_CHARS + 1)}) is None
    assert serialize_event({"unsupported": object()}) is None


def test_repetition_threshold_is_respected():
    cycle = [("reasoning", "x"), ("tools", "same")]
    assert has_repeated_event_cycle(cycle * 2, 2)
    assert not has_repeated_event_cycle(cycle * 3, 4)
    assert has_repeated_event_cycle(cycle * 4, 4)


def test_repeated_text_inside_one_response_is_not_a_cycle():
    detector = ReasoningLoopDetector(repetitions=3)
    detector.start_response()
    detector.add_reasoning("hello " * 10)
    detector.finish_response()
    assert not has_repeated_event_cycle(detector.events, 3)
