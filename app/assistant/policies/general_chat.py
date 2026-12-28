from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import ToolCall, ToolMessage

from app.assistant.workflow_policy import WorkflowPolicy

if TYPE_CHECKING:
    from app.assistant.state.orchestrator import ChildOutcome, EvaluationDecision


class GeneralChatPolicy(WorkflowPolicy):
    """No-op tool and retry policy for the general-chat capability."""

    write_tool_ids = frozenset()


    def validate_input(self, text: str) -> bool:
        del text
        return True

    def validate_tool_results(
        self,
        calls: Sequence[ToolCall],
        results: Sequence[ToolMessage],
    ) -> bool:
        return not calls and not results

    def allow_retry(
        self,
        *,
        decision: EvaluationDecision,
        outcome: ChildOutcome,
    ) -> bool:
        del decision, outcome
        return True

