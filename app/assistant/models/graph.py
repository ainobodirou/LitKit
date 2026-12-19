from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool


@dataclass(frozen=True)
class TaskConfiguration:
    model: BaseChatModel
    child_alias: str
    review_alias: str
    distiller_alias: str
    child_temperature: float
    distiller_temperature: float
    system_prompt: str
    open_tools: Callable[[], AbstractAsyncContextManager[Sequence[BaseTool]]]
    approved_tool_ids: tuple[str, ...]
