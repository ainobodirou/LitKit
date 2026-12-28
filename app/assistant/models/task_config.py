from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from app.llm.models import ModelRole
from app.assistant.workflow_policy import WorkflowPolicy
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool


@dataclass(frozen=True)
class TaskConfiguration:
    model: BaseChatModel
    child: ModelRole
    reviewer: ModelRole
    distiller: ModelRole
    child_temperature: float
    distiller_temperature: float
    system_prompt: str | Callable[[], str]
    open_tools: Callable[[], AbstractAsyncContextManager[Sequence[BaseTool]]]
    approved_tool_ids: tuple[str, ...]
    workflow_policy: WorkflowPolicy
    private_owner_id: str | None = None


