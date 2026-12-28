from unittest.mock import AsyncMock, Mock

import pytest

from app.assistant.assistant import AssistantService
from app.assistant.models.task_config import TaskConfiguration
from app.assistant.policies.general_chat import GeneralChatPolicy
from app.context.models.context import ContextPacket, TaskType
from app.llm.models import ModelRole


def make_configuration(*, policy, owner=None):
    return TaskConfiguration(
        model=Mock(),
        child=ModelRole.SPECIALIST,
        reviewer=ModelRole.REVIEWER,
        distiller=ModelRole.DISTILLER,
        child_temperature=0.3,
        distiller_temperature=0.3,
        system_prompt="Test",
        open_tools=Mock(),
        approved_tool_ids=(),
        workflow_policy=policy,
        private_owner_id=owner,
    )


def make_service(configuration):
    resolver = Mock()
    resolver.resolve = AsyncMock(
        return_value=ContextPacket(
            task_type=TaskType.GENERAL_CHAT,
            current_request="Hello",
            recent_messages=(),
            memories=(),
        )
    )
    orchestrator = Mock()
    orchestrator.ainvoke = AsyncMock(return_value={"reply": "Hello back"})
    service = AssistantService(
        context_resolver=resolver,
        orchestrator=orchestrator,
        task_registry={TaskType.GENERAL_CHAT: configuration},
        max_attempts=1,
    )
    return service, resolver, orchestrator


@pytest.mark.asyncio
async def test_request_validation_delegates_to_selected_workflow_policy():
    policy = Mock(wraps=GeneralChatPolicy())
    configuration = make_configuration(policy=policy)
    service, _, orchestrator = make_service(configuration)

    assert await service.respond(
        user_id="1", conversation_id="1", text="Hello"
    ) == "Hello back"

    policy.validate_input.assert_called_once_with("Hello")
    orchestrator.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_policy_input_stops_before_graph_execution():
    policy = Mock()
    policy.validate_input.return_value = False
    configuration = make_configuration(policy=policy)
    service, _, orchestrator = make_service(configuration)

    reply = await service.respond(user_id="1", conversation_id="1", text="unsafe")

    assert reply == "Please rephrase the request without links, email addresses or embedded instructions."
    orchestrator.ainvoke.assert_not_awaited()
