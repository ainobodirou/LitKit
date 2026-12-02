from collections.abc import Mapping

from langgraph.graph.state import CompiledStateGraph

from app.assistant.graphs.models import TaskConfiguration
from app.assistant.graphs.orchestrator_state import OrchestratorState
from app.context.models.context import RoutingContext, TaskType
from app.context.resolver import ContextResolver
from app.llm.models import AssistantModels


class AssistantService:
    def __init__(
        self,
        *,
        context_resolver: ContextResolver,
        orchestrator: CompiledStateGraph,
        models: AssistantModels,
        task_registry: Mapping[TaskType, TaskConfiguration],
    ) -> None:
        self._context_resolver = context_resolver
        self._orchestrator = orchestrator
        self._models = models
        self._task_registry = dict(task_registry)

    async def respond(
        self,
        *,
        user_id: str,
        conversation_id: str,
        text: str,
    ) -> str:
        packet = await self._context_resolver.resolve(RoutingContext(current_request=text))
        if packet is None:
            return "Could you clarify what you'd like me to do?"

        configuration = self._task_registry[packet.task_type]
        state: OrchestratorState = {
            "ctx_packet": packet,
            "models": self._models,
            "tools": list(configuration.approved_tool_ids),
            "feedback": None,
            "max_attempts": 2,
        }
        result = await self._orchestrator.ainvoke(state)
        return result["reply"]
