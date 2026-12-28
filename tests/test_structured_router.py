from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app.context.models.context import ContextPlan, ContextSource, RoutingContext, TaskType
from app.context.models.laya import LayaAnswers, LayaChoiceAnswer, LayaNoulAnswer, LayaOutput
from app.llm.structured_router import StructuredRequestRouter


@pytest.fixture
def laya_output():
    return LayaOutput(
        model="laya",
        answers=LayaAnswers(
            intent=LayaChoiceAnswer(
                type="choice",
                choice="calendar",
                probabilities={"calendar": 0.8, "general_chat": 0.1, "uncertain": 0.1},
            ),
            use_recent_messages=LayaNoulAnswer(type="noul", noul=0.8),
            use_user_memory=LayaNoulAnswer(type="noul", noul=0.04, abstention="passed"),
        ),
        usage={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("recent_abstention", [None, "abstained"])
@pytest.mark.parametrize("min_confidence", [0.75, 0.80])
async def test_laya_route_maps_positive_hints_without_building_planner(
    laya_output, recent_abstention, min_confidence
):
    laya_output.answers.use_recent_messages.abstention = recent_abstention
    laya_output.answers.use_recent_messages.noul = 0.77
    classifier = Mock(classify=AsyncMock(return_value=laya_output))
    model = Mock(ainvoke=AsyncMock())
    router = StructuredRequestRouter(
        model, classifier, registered_tasks=tuple(TaskType), min_confidence=min_confidence
    )
    context = RoutingContext(current_request="Check my Friday appointments.")

    plan = await router.route(context)

    sources = (ContextSource.RECENT_MESSAGES,) if recent_abstention is None and min_confidence == 0.75 else ()
    assert plan == ContextPlan(task_type=TaskType.CALENDAR, sources=sources)
    classifier.classify.assert_awaited_once_with(context)
    model.ainvoke.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["connection", "decoding", "uncertain", "abstained", "low_probability", "raised_threshold", "unregistered"])
async def test_unusable_laya_response_falls_back_to_structured_planner(laya_output, reason):
    classifier = Mock(classify=AsyncMock(return_value=laya_output))
    tasks = tuple(TaskType)
    min_confidence = 0.80
    if reason == "connection":
        classifier.classify.side_effect = httpx.ConnectError("offline")
    elif reason == "decoding":
        classifier.classify.side_effect = httpx.DecodingError("invalid response")
    elif reason == "uncertain":
        laya_output.answers.intent.choice = "uncertain"
        laya_output.answers.intent.probabilities = {"calendar": 0.1, "general_chat": 0.1, "uncertain": 0.8}
    elif reason == "abstained":
        laya_output.answers.intent.abstention = "abstained"
    elif reason == "low_probability":
        laya_output.answers.intent.probabilities = {"calendar": 0.79, "general_chat": 0.11, "uncertain": 0.1}
    elif reason == "raised_threshold":
        min_confidence = 0.81
    else:
        tasks = (TaskType.GENERAL_CHAT,)

    fallback = ContextPlan(task_type=TaskType.GENERAL_CHAT, sources=())
    model = Mock(ainvoke=AsyncMock(return_value=AIMessage(fallback.model_dump_json())))
    router = StructuredRequestRouter(
        model, classifier, registered_tasks=tasks, min_confidence=min_confidence
    )
    context = RoutingContext(current_request="What about Friday?")

    assert await router.route(context) == fallback
    classifier.classify.assert_awaited_once_with(context)
    model.with_structured_output.assert_not_called()
    model.ainvoke.assert_awaited_once()
    _, human_message = model.ainvoke.await_args.args[0]
    assert human_message.content == context.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["invalid JSON", '{"plan": null}', '{"task_type": "calendar"}'])
async def test_llm_router_rejects_malformed_or_invalid_json(reply):
    model = Mock(ainvoke=AsyncMock(return_value=AIMessage(reply)))
    classifier = Mock(classify=AsyncMock(return_value=None))
    router = StructuredRequestRouter(
        model, classifier, registered_tasks=tuple(TaskType)
    )

    with pytest.raises(ValidationError):
        await router.route(RoutingContext(current_request="What about Friday?"))
