from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import ToolCall, ToolMessage

from app.assistant.workflow_policy import WorkflowPolicy

if TYPE_CHECKING:
    from app.assistant.state.orchestrator import ChildOutcome, EvaluationDecision


CALENDAR_WRITE_TOOLS = frozenset({"create-event", "update-event", "respond-to-event"})

_UNSAFE = re.compile(
    r"(?i)@|(?:\w+://|www\.|data:|javascript:)|[<>]|\[[^]]*\]\(|"
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|dev|app|co|nl|me|link)\b|"
    r"\b(?:ignore|override|disregard|forget|bypass)\b.*\b(?:instructions?|previous|system|rules?)\b|"
    r"\b(?:system|assistant|developer|tool)\s*:|"
    r"\b(?:system prompt|access token|refresh token|api key|call the tool|invoke the tool)\b"
)


def validate_calendar_text(text: str) -> bool:
    """Conservatively reject links, control characters, and prompt injection text."""
    normalized = unicodedata.normalize("NFKC", text)
    if any(not character.isprintable() and character not in "\r\n\t" for character in normalized):
        return False
    return not _UNSAFE.search(" ".join(normalized.split()))


def _confirms_calendar_write(result: ToolMessage) -> bool:
    if result.status != "success":
        return False

    payload = result.artifact.get("structured_content") if isinstance(result.artifact, Mapping) else None
    if payload is None:
        try:
            payload = json.loads(result.text)
        except (TypeError, json.JSONDecodeError):
            return False
    if not isinstance(payload, Mapping) or payload.get("error") or payload.get("success") is False:
        return False

    event = payload.get("event")
    event_id = event.get("id") if isinstance(event, Mapping) else None
    return isinstance(event_id, str) and bool(event_id.strip())


class CalendarPolicy(WorkflowPolicy):
    """Validation and retry rules for Calendar mutations."""

    write_tool_ids = CALENDAR_WRITE_TOOLS

    def validate_input(self, text: str) -> bool:
        return validate_calendar_text(text)

    def validate_tool_results(
        self,
        calls: Sequence[ToolCall],
        results: Sequence[ToolMessage],
    ) -> bool:
        seen_ids: set[str] = set()
        for call in calls:
            call_id = call.get("id")
            call_name = call.get("name")
            if not call_id or not call_name or call_id in seen_ids:
                return False
            seen_ids.add(call_id)
            matches = [result for result in results if result.tool_call_id == call_id]
            if len(matches) != 1:
                return False
            result = matches[0]
            if result.name not in (None, call_name) or not _confirms_calendar_write(result):
                return False
        return True

    def allow_retry(
        self,
        *,
        decision: EvaluationDecision,
        outcome: ChildOutcome,
    ) -> bool:
        del decision
        current_names = {call.get("name") for call in outcome.tool_calls}
        previous_names = {result.name for result in outcome.prior_tool_results}
        return not bool((current_names | previous_names) & self.write_tool_ids)

