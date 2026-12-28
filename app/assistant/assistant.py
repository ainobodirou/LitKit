import logging
from collections.abc import Mapping

from langgraph.graph.state import CompiledStateGraph

from app.assistant.models.task_config import TaskConfiguration
from app.assistant.state.orchestrator import OrchestratorState
from app.context.models.context import RoutingContext, TaskType
from app.context.resolver import ContextResolver
from app.mcp.google_oauth import CalendarError
from pydantic import ValidationError

logger = logging.getLogger(__name__)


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

    @staticmethod
    def _validate_request(
        *,
        configuration: TaskConfiguration,
        user_id: str,
        conversation_id: str,
        text: str,
        private_chat: bool,
    ) -> str | None:
        owner = configuration.private_owner_id
        if owner is not None and not (private_chat and user_id == conversation_id == owner):
            return "Calendar access is available only in the owner's private chat."
        if not configuration.workflow_policy.validate_input(text):
            return "Please rephrase the request without links, email addresses or embedded instructions."
        return None

    async def respond(
        self,
        *,
        user_id: str,
        conversation_id: str,
        text: str,
        private_chat: bool = False,
    ) -> str:
        packet = await self._context_resolver.resolve(RoutingContext(current_request=text))
        if packet is None:
            return "Could you clarify what you'd like me to do?"

        configuration = self._task_registry[packet.task_type]
        validation_error = self._validate_request(
            configuration=configuration,
            user_id=user_id,
            conversation_id=conversation_id,
            text=text,
            private_chat=private_chat,
        )
        if validation_error is not None:
            return validation_error
        state: OrchestratorState = {
            "ctx_packet": packet,
            "configuration": configuration,
            "feedback": None,
            "max_attempts": self._max_attempts,
        }
        try:
            result = await self._orchestrator.ainvoke(state)
        except CalendarError as error:
            return str(error)
        except ValidationError as error:
            locations = sorted(
                {
                    ".".join(str(part) for part in item.get("loc", ())) or "root"
                    for item in error.errors(include_input=False)
                }
            )
            logger.error(
                "Assistant graph validation failed: fields=%s count=%d",
                ",".join(locations) or "unknown",
                len(locations),
            )
            return "I couldn't process that request. Please try again."
        if configuration.private_owner_id is not None and not configuration.workflow_policy.validate_input(
            result["reply"]
        ):
            return "I couldn't safely share that calendar reply."
        return result["reply"]
