from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from langchain_core.messages import ToolCall, ToolMessage

if TYPE_CHECKING:
    from app.assistant.state.orchestrator import ChildOutcome, EvaluationDecision


class WorkflowPolicy(Protocol):
    """Capability-specific rules used by the otherwise generic graph."""

    write_tool_ids: frozenset[str]

    def validate_input(self, text: str) -> bool:
        """Return whether the user input is safe for this capability."""
        ...

    def validate_tool_results(
        self,
        calls: Sequence[ToolCall],
        results: Sequence[ToolMessage],
    ) -> bool:
        """Return whether the selected mutating calls completed safely."""
        ...

    def allow_retry(
        self,
        *,
        decision: EvaluationDecision,
        outcome: ChildOutcome,
    ) -> bool:
        """Return whether another attempt is safe for this capability."""
        ...
