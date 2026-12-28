import logging
from collections.abc import Collection

from httpx import HTTPError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import TypeAdapter

from app.assistant.prompts import CONTEXT_PLANNER_PROMPT
from app.config import DEFAULT_LAYA_MIN_CONFIDENCE
from app.context.classifier import RequestClassifier
from app.llm.models import ModelRole
from app.context.models.context import (
    ContextPlan,
    ContextSource,
    RoutingContext,
    TaskType,
)
## Structured Request Router:
#    Routes user message to matching task from the task regestry and packages the ContextPlan
#    classify() talks to Laya decision-model over httpx client. LLM routing is provided as fallback
 

logger = logging.getLogger(__name__)

_ROUTING_RESPONSE = TypeAdapter(ContextPlan | None)


class StructuredRequestRouter:
    def __init__(
        self,
        model: BaseChatModel,
        request_classifier: RequestClassifier,
        *,
        registered_tasks: Collection[TaskType],
        min_confidence: float = DEFAULT_LAYA_MIN_CONFIDENCE,
    ) -> None:
        self._model = model
        self._request_classifier = request_classifier
        self._tasks = tuple(registered_tasks)
        self._min_confidence = min_confidence

    async def route(self, routing_context: RoutingContext) -> ContextPlan | None:
        return await self.classify(routing_context)

    async def classify(self, routing_context: RoutingContext) -> ContextPlan | None:
        try:
            output = await self._request_classifier.classify(routing_context)
        except HTTPError as error:
            logger.warning("Laya classification failed: error=%s", type(error).__name__)
            output = None
        if output is None:
            logger.info("Laya request failed, trying LiteLLM routing")
            return await self.route_llm(routing_context)

        intent = output.answers.intent
        task = next((task for task in self._tasks if task.value == intent.choice), None)
        selected_probability = intent.probabilities.get(intent.choice)
        unusable_reasons: list[str] = []
        if task is None:
            unusable_reasons.append("unregistered_intent")
        if intent.abstention == "abstained":
            unusable_reasons.append("abstained")
        if intent.low_confidence:
            unusable_reasons.append("low_confidence_flag")
        if selected_probability is None or selected_probability < self._min_confidence:
            unusable_reasons.append("below_threshold")
        if unusable_reasons:
            logger.warning(
                "Laya intent unusable: intent=%s probability=%s threshold=%.3f "
                "abstention=%s low_confidence=%s reasons=%s; trying LiteLLM routing",
                intent.choice,
                selected_probability,
                self._min_confidence,
                intent.abstention,
                intent.low_confidence,
                ",".join(unusable_reasons),
            )
            return await self.route_llm(routing_context)

        hints = (
            (ContextSource.RECENT_MESSAGES, output.answers.use_recent_messages),
            (ContextSource.USER_MEMORY, output.answers.use_user_memory),
        )
        sources = tuple(
            source
            for source, answer in hints
            if answer.noul > 0.5
            and answer.noul >= self._min_confidence
            and answer.abstention != "abstained"
            and not answer.low_confidence
        )
        logger.info(
            "Laya route accepted: task=%s probability=%.4f sources=%s",
            task.value,
            selected_probability,
            ",".join(source.value for source in sources) or "none",
        )
        return ContextPlan(task_type=task, sources=sources)

    async def route_llm(self, routing_context: RoutingContext) -> ContextPlan | None:
        task_types = "\n".join(f"- {task.value}" for task in self._tasks)
        prompt = CONTEXT_PLANNER_PROMPT.format(task_types=task_types)
        response = await self._model.ainvoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=routing_context.model_dump_json()),
            ],
            model=ModelRole.ORCHESTRATOR.value,
        )
        plan = _ROUTING_RESPONSE.validate_json(response.text)
        logger.info("LiteLLM route: %s", plan.task_type.value if plan else "needs clarification")
        return plan
