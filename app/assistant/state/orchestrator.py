from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from langchain_core.messages import ToolCall, ToolMessage

from app.assistant.models.task_config import TaskConfiguration
from app.context.models.context import ContextPacket, ContextSource, RecentMessage


@dataclass(frozen=True)
class RetrievedContext:
    source: ContextSource
    query: str
    text: str


@dataclass(frozen=True)
class PreparedContext:
    current_request: str
    retrieved_context: RetrievedContext | None
    feedback: str | None
    tool_ids: tuple[str, ...]
    recent_messages: tuple[RecentMessage, ...] = ()
    memory_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChildOutcome:
    candidate_reply: str
    tool_calls: tuple[ToolCall, ...]
    tool_results: tuple[ToolMessage, ...]
    available_tool_ids: tuple[str, ...] = ()
    prior_tool_results: tuple[ToolMessage, ...] = ()


@dataclass(frozen=True)
class EvaluationDecision:
    verdict: Literal["accept", "repair", "needs_input", "blocked"]
    feedback: str | None = None
    reply: str | None = None


class OrchestratorState(TypedDict):
    ctx_packet: ContextPacket ##reference to downstream context packet
    configuration: TaskConfiguration
    feedback: str | None ## lates feedback
    max_attempts: int
    retrieved_context: NotRequired[RetrievedContext | None]
    prepared_context: NotRequired[PreparedContext]
    outcome: NotRequired[ChildOutcome]
    verdict: NotRequired[Literal["accept", "repair", "needs_input", "blocked", "exhausted"]]
    reply: NotRequired[str]

