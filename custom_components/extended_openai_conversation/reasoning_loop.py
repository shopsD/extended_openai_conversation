"""Detect exact reasoning cycles within a single agent turn."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

MAX_PASSAGE_CHARS = 8192
CHECK_INTERVAL_CHARS = 512
MAX_EVENT_CYCLE = 32
MAX_EVENT_CHARS = 65536


def serialize_event(value: Any) -> str | None:
    """Serialize a complete event, or decline comparison if it is too large."""
    parts: list[str] = []
    length = 0
    try:
        for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False).iterencode(
            value
        ):
            length += len(part)
            if length > MAX_EVENT_CHARS:
                return None
            parts.append(part)
    except TypeError, ValueError, RecursionError:
        return None
    return "".join(parts)


def has_repeated_event_cycle(events: list[tuple[str, Any]], repetitions: int) -> bool:
    """Check complete response/tool cycles, excluding cycles without reasoning."""
    for width in range(2, min(MAX_EVENT_CYCLE, len(events) // repetitions) + 1):
        cycle = events[-width:]
        if not any(
            kind == "reasoning" and value
            for kind, value in cycle
            if isinstance(value, str)
        ):
            continue
        if all(
            events[-width * (index + 1) : -width * index] == cycle
            for index in range(1, repetitions)
        ):
            return True
    return False


@dataclass
class ReasoningLoopDetector:
    """Keep bounded per-turn data for streaming and response-cycle checks."""

    repetitions: int
    response_reasoning: str = ""
    response_content: str = ""
    response_truncated: bool = False
    events: list[tuple[str, Any]] = field(default_factory=list)

    def start_response(self) -> None:
        """Reset stream data without discarding earlier completed cycles."""
        self.response_reasoning = ""
        self.response_content = ""
        self.response_truncated = False

    def add_reasoning(self, chunk: str) -> None:
        """Buffer reasoning until the response completes."""
        window = MAX_PASSAGE_CHARS * self.repetitions + CHECK_INTERVAL_CHARS
        if len(self.response_reasoning) + len(chunk) > window:
            self.response_truncated = True
        self.response_reasoning = (self.response_reasoning + chunk)[-window:]

    def add_content(self, chunk: str) -> None:
        """Keep assistant content when comparing response/tool cycles."""
        window = MAX_PASSAGE_CHARS * self.repetitions + CHECK_INTERVAL_CHARS
        if len(self.response_content) + len(chunk) > window:
            self.response_truncated = True
        self.response_content = (self.response_content + chunk)[-window:]

    def finish_response(self) -> None:
        """Record a complete model response for response/tool cycle checks."""
        if self.response_truncated:
            # Never infer equality from matching truncated prefixes or tails.
            self.add_event("unmatchable", object())
            return
        self.add_event("reasoning", self.response_reasoning)
        self.add_event("content", self.response_content)

    def add_event(self, kind: str, value: Any) -> None:
        """Record a complete event while bounding the number of saved events."""
        self.events.append((kind, value))
        del self.events[: -(MAX_EVENT_CYCLE * self.repetitions)]
