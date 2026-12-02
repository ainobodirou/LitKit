from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict
from typing_extensions import TypedDict


@dataclass(frozen=True)
class Memory:
    id: str
    content: str
    type: str
    created_at: datetime
    relevance: float | None = None
    source_id: str | None = None


class TaskType(str, Enum):
    GENERAL_CHAT = "general_chat"
    CALENDAR = "calendar"


class ContextSource(str, Enum):
    RECENT_MESSAGES = "recent_messages"
    ACTIVE_TASK = "active_task"
    USER_MEMORY = "user_memory"
    RECENT_EVENTS = "recent_events"
    KNOWLEDGE = "knowledge"
    EXTERNAL_STATE = "external_state"


@dataclass(frozen=True)
class TaskContextPolicy:
    allowed_sources: tuple[ContextSource, ...]
    max_memories: int = 0


class RecentMessage(TypedDict):
    role: Literal["user", "assistant"]
    text: str


class PendingWorkflow(TypedDict):
    task_type: TaskType
    awaiting: str


class RoutingContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    current_request: str
    recent_messages: tuple[RecentMessage, ...] | None = None
    last_workflow: TaskType | None = None
    pending_workflow: PendingWorkflow | None = None


class ContextPlan(BaseModel):
    task_type: TaskType
    sources: tuple[ContextSource, ...]


class RoutingDecision(BaseModel):
    plan: ContextPlan | None


class ContextPacket(BaseModel):
    task_type: TaskType
    recent_messages: tuple[RecentMessage, ...]
    current_request: str
    memories: tuple[Memory, ...]
    allowed_resources: tuple[ContextSource, ...] | None = None
