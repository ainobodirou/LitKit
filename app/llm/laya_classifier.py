import logging

import httpx
from pydantic import ValidationError

from app.assistant.prompts import LAYA_CONTINUES_ACTIVE_TASK_QUESTION, LAYA_QUESTIONS
from app.context.classifier import LayaOutput
from app.context.models.context import RoutingContext

logger = logging.getLogger(__name__)


class LayaClassifier:
    def __init__(
        self, client: httpx.AsyncClient
    ) -> None:
        self._client = client

    async def classify(self, routing_context: RoutingContext) -> LayaOutput:
        questions = dict(LAYA_QUESTIONS)
        if routing_context.pending_workflow is not None:
            questions["continues_active_task"] = LAYA_CONTINUES_ACTIVE_TASK_QUESTION

        response = await self._client.post(
            "/custom-laya/systemone",
            json={
                "state": routing_context.model_dump(mode="json"),
                "questions": questions,
            },
            follow_redirects=False,
        )
        logger.info("Laya response received: status=%s", response.status_code)
        response.raise_for_status()

        try:
            output = LayaOutput.model_validate_json(response.content)
        except ValidationError as error:
            raise httpx.DecodingError(
                "Invalid Laya response payload.", request=response.request
            ) from error

        if routing_context.pending_workflow is not None and output.answers.continues_active_task is None:
            raise httpx.DecodingError(
                "Laya response is missing the requested continuity answer.",
                request=response.request,
            )
        intent = output.answers.intent
        logger.info(
            "Laya response parsed: model=%s intent=%s probabilities=%s "
            "abstention=%s low_confidence=%s recent_noul=%.3f memory_noul=%.3f",
            output.model,
            intent.choice,
            {name: round(value, 4) for name, value in intent.probabilities.items()},
            intent.abstention,
            intent.low_confidence,
            output.answers.use_recent_messages.noul,
            output.answers.use_user_memory.noul,
        )
        return output
