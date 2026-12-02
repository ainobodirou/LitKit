from collections.abc import Collection

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.assistant.prompts import CONTEXT_PLANNER_PROMPT
from app.context.models.context import ContextPlan, RoutingContext, RoutingDecision, TaskType


class StructuredRequestRouter:
    def __init__(
        self, model: BaseChatModel, *, registered_tasks: Collection[TaskType]
    ) -> None:
        task_types = "\n".join(f"- {task.value}" for task in registered_tasks)
        self._prompt = CONTEXT_PLANNER_PROMPT.format(task_types=task_types)
        self._planner = model.with_structured_output(
            RoutingDecision,
            method="function_calling",
            include_raw=False,
        )

    async def route(self, routing_context: RoutingContext) -> ContextPlan | None:
        response = await self._planner.ainvoke(
            [
                SystemMessage(content=self._prompt),
                HumanMessage(content=routing_context.model_dump_json()),
            ],
            model="orchestrator",
        )
        if response is None:
            return None
        return RoutingDecision.model_validate(response).plan
