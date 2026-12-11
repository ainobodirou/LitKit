from collections.abc import Mapping

from langgraph.graph.state import CompiledStateGraph

from app.assistant.models.graph import TaskConfiguration
from app.assistant.state.orchestrator import OrchestratorState
from app.context.models.context import RoutingContext, TaskType
from app.context.resolver import ContextResolver


class AssistantService:
    def __init__(
        self,
        *,
        context_resolver: ContextResolver,
        orchestrator: CompiledStateGraph,
        task_registry: Mapping[TaskType, TaskConfiguration],
        max_attempts: int,
    ) -> None:
        self._context_resolver = context_resolver
        self._orchestrator = orchestrator
        self._task_registry = dict(task_registry)
        self._max_attempts = max_attempts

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
            "configuration": configuration,
            "feedback": None,
            "max_attempts": self._max_attempts,
        }
        result = await self._orchestrator.ainvoke(state)
        return result["reply"]
