"""Track the live activities of an agent's conversation turns."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from homeassistant.exceptions import HomeAssistantError

_REASONING_UPDATE_INTERVAL = 0.25


@dataclass
class ActiveTurn:
    """A single currently running turn."""

    task: asyncio.Task[Any]
    activity: str = "thinking"
    function: str | None = None
    reasoning: list[str] = field(default_factory=list)
    reasoning_response_started: bool = False
    pending_reasoning: list[str] = field(default_factory=list)
    reasoning_loop_detected: bool = False


@dataclass
class AgentActivity:
    """Current turns belonging to one agent."""

    entity_id: str | None = None
    conversations: dict[str, ActiveTurn] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    last_state: str = "idle"
    listeners: set[Callable[[], None]] = field(default_factory=set)
    _reasoning_timer: asyncio.TimerHandle | None = field(default=None, repr=False)

    def notify(self) -> None:
        """Notify observers that activity changed."""
        for listener in tuple(self.listeners):
            listener()

    def queue_reasoning(self, turn: ActiveTurn, chunk: str) -> None:
        """Batch reasoning chunks so streaming does not publish every token."""
        if not turn.reasoning_response_started:
            turn.reasoning.append("")
            turn.reasoning_response_started = True
        turn.pending_reasoning.append(chunk)
        if self._reasoning_timer is None:
            self._reasoning_timer = asyncio.get_running_loop().call_later(
                _REASONING_UPDATE_INTERVAL, self.flush_reasoning
            )

    def flush_reasoning(self, *, notify: bool = True) -> None:
        """Publish buffered reasoning and cancel any pending scheduled flush."""
        if self._reasoning_timer is not None:
            self._reasoning_timer.cancel()
            self._reasoning_timer = None
        changed = False
        for turn in self.conversations.values():
            if turn.pending_reasoning:
                turn.reasoning[-1] += "".join(turn.pending_reasoning)
                turn.pending_reasoning.clear()
                changed = True
        if changed and notify:
            self.notify()

    def cancel(self, conversation_id: str) -> None:
        """Cancel one turn unless it is compacting."""
        turn = self.conversations.get(conversation_id)
        if turn is None or turn.task.done():
            raise HomeAssistantError("No active turn for this conversation")
        if turn.activity == "compacting":
            raise HomeAssistantError(
                "Cannot cancel while the conversation is compacting"
            )
        turn.task.cancel()


@dataclass
class ActivityRegistry:
    """Activity for all agents on an endpoint."""

    agents: dict[str, AgentActivity] = field(default_factory=dict)

    def agent(self, subentry_id: str) -> AgentActivity:
        """Return an agent's shared activity record."""
        return self.agents.setdefault(subentry_id, AgentActivity())
