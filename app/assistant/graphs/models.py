from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from langchain_core.tools import BaseTool

from app.llm.types import ModelRole


@dataclass(frozen=True)
class TaskConfiguration:
    model_role: ModelRole
    system_prompt: str
    open_tools: Callable[[], AbstractAsyncContextManager[Sequence[BaseTool]]]
    approved_tool_ids: tuple[str, ...]
