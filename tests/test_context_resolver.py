import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from app.assistant.dispatcher import WorkflowDispatcher
from app.assistant.service import AssistantService
from app.context.models.context import ContextPlan, ContextSource, Memory, RoutingContext, TaskType
from app.context.policies import TASK_POLICIES, policies_for_tasks
from app.context.repositories import MemoryRepo
from app.context.resolver import ContextResolver
from app.llm.embeddings import EmbeddingService


def test_policies_for_tasks_only_returns_registered_task_policies():
    policies = policies_for_tasks((TaskType.GENERAL_CHAT,))

    assert policies == {TaskType.GENERAL_CHAT: TASK_POLICIES[TaskType.GENERAL_CHAT]}


@pytest.fixture
def context_dependencies():
    planner_model = Mock()
    planner = planner_model.with_structured_output.return_value
    planner.ainvoke = AsyncMock()
    embedding_service = Mock(spec=EmbeddingService)
    repo = Mock(spec=MemoryRepo)
    resolver = ContextResolver(
        planner_model=planner_model,
        embedding_service=embedding_service,
        policies=TASK_POLICIES,
        memory_repo=repo,
    )
    return resolver, planner, embedding_service, repo


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task", "sources"),
    [
        (TaskType.CALENDAR, (ContextSource.USER_MEMORY,)),
        (TaskType.GENERAL_CHAT, ()),
    ],
)
async def test_service_resolves_context_and_dispatches(
    context_dependencies, task, sources
):
    resolver, planner, embedding_service, repo = context_dependencies
    planner.ainvoke.return_value = ContextPlan(task_type=task, sources=sources)
    vector = (0.25,) * 384
    embedding_service.model_name = "test-embedding-model"
    embedding_service.embed_query.return_value = vector
    memory = Memory(
        id="memory-1",
        content="Prefers morning appointments",
        type="preference",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    repo.find_relevant.return_value = (memory,)
    agents = {
        TaskType.CALENDAR: Mock(run=AsyncMock(return_value="Calendar response")),
        TaskType.GENERAL_CHAT: Mock(run=AsyncMock(return_value="Chat response")),
    }
    service = AssistantService(
        context_resolver=resolver,
        dispatcher=WorkflowDispatcher(agents=agents),
    )
    request = "Can you help me plan tomorrow?"

    response = await service.respond(user_id="user", conversation_id="chat", text=request)

    selected_agent = agents[task]
    selected_agent.run.assert_awaited_once()
    packet = selected_agent.run.await_args.args[0]
    assert response == selected_agent.run.return_value
    assert packet.task_type == task
    assert packet.current_request == request
    assert packet.recent_messages == ()
    assert packet.allowed_resources == TASK_POLICIES[task].allowed_sources
    for other_task, agent in agents.items():
        if other_task != task:
            agent.run.assert_not_called()
    if ContextSource.USER_MEMORY in sources:
        embedding_service.embed_query.assert_awaited_once_with(text=request)
        repo.find_relevant.assert_awaited_once_with(
            embedding_model="test-embedding-model",
            query_embedding=vector,
            limit=TASK_POLICIES[task].max_memories,
        )
        assert packet.memories == (memory,)
    else:
        embedding_service.embed_query.assert_not_called()
        repo.find_relevant.assert_not_called()
        assert packet.memories == ()

    _, snapshot = planner.ainvoke.await_args.args[0]
    assert json.loads(snapshot.content) == {
        "current_request": request,
        "recent_messages": None,
        "last_workflow": None,
        "pending_workflow": None,
    }


@pytest.mark.asyncio
async def test_disallowed_source_is_rejected_before_memory_lookup(context_dependencies):
    resolver, planner, embedding_service, repo = context_dependencies
    planner.ainvoke.return_value = ContextPlan(
        task_type=TaskType.CALENDAR,
        sources=(ContextSource.USER_MEMORY, ContextSource.EXTERNAL_STATE),
    )

    with pytest.raises(ValueError, match="Requested sources out of task scope"):
        await resolver.resolve(RoutingContext(current_request="Check my calendar."))

    embedding_service.embed_query.assert_not_called()
    repo.find_relevant.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("history", "sources"),
    [
        ((), (ContextSource.RECENT_MESSAGES,)),
        (({"role": "assistant", "text": "Which date works?"},), ()),
        (
            ({"role": "assistant", "text": "Which date works?"},),
            (ContextSource.RECENT_MESSAGES,),
        ),
    ],
)
async def test_pending_snapshot_preserves_history_when_requested(
    context_dependencies, history, sources
):
    resolver, planner, _, _ = context_dependencies
    planner.ainvoke.return_value = ContextPlan(task_type=TaskType.CALENDAR, sources=sources)
    context = RoutingContext(
        current_request="Friday works.",
        recent_messages=history,
        last_workflow=TaskType.CALENDAR,
        pending_workflow={"task_type": TaskType.CALENDAR, "awaiting": "new_date"},
    )

    packet = await resolver.resolve(context)

    assert packet.recent_messages == (history if sources else ())
    _, snapshot = planner.ainvoke.await_args.args[0]
    assert json.loads(snapshot.content) == {
        "current_request": "Friday works.",
        "recent_messages": list(history),
        "last_workflow": "calendar",
        "pending_workflow": {"task_type": "calendar", "awaiting": "new_date"},
    }
