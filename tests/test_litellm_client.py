import json
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from app.assistant.childfactory import ChildFactory
from app.assistant.models.task_config import TaskConfiguration
from app.assistant.policies.calendar import CalendarPolicy
from app.config import InferenceSettings
from app.context.models.context import ContextPlan, RoutingContext, TaskType
from app.llm.litellm_client import LiteLLMClient
from app.llm.structured_router import StructuredRequestRouter
from app.llm.models import ModelRole


@pytest.fixture
def proxy_settings():
    return InferenceSettings(
        _env_file=None,
        litellm_base_url="http://litellm.test/proxy/v1",
        litellm_api_key="test-virtual-key",
        litellm_orchestrator_model="mock-orchestrator",
        litellm_specialist_model="mock-specialist",
        litellm_distiller_model="mock-distiller",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_type", "alias"),
    [
        ("specialist", "mock-specialist"),
        ("orchestrator", "mock-orchestrator"),
        ("distiller", "mock-distiller"),
    ],
)
async def test_proxy_uses_virtual_key_and_configured_alias(proxy_settings, model_type, alias):
    models = []
    messages = [{"role": "user", "content": "Hello"}]

    def handle(request):
        body = json.loads(request.content)
        assert request.url.path == "/proxy/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-virtual-key"
        assert request.headers["Content-Length"] == str(len(request.content))
        assert body["messages"] == messages
        assert body["temperature"] == 0.3
        models.append(body["model"])
        return httpx.Response(200, json={"model": body["model"]})

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        assert await client.chat_completions(model_type, messages, temperature=0.3) == {"model": alias}
        assert not client.is_closed

    assert models == [alias]
    assert client.is_closed


@pytest.mark.asyncio
async def test_gateway_uses_alias_and_timeout_from_environment(proxy_settings, monkeypatch):
    monkeypatch.setenv("LITELLM_ORCHESTRATOR_MODEL", "home-orchestrator")
    monkeypatch.setenv("LITELLM_TIMEOUT", "12.5")
    settings = InferenceSettings(
        _env_file=None,
        litellm_base_url=proxy_settings.litellm_base_url,
        litellm_api_key=proxy_settings.litellm_api_key,
    )

    def respond(request):
        assert request.extensions["timeout"]["read"] == 12.5
        return httpx.Response(200, json={"model": json.loads(request.content)["model"]})

    async with LiteLLMClient(settings, transport=httpx.MockTransport(respond)) as client:
        assert await client.chat_completions("orchestrator", []) == {"model": "home-orchestrator"}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 429, 503])
async def test_gateway_status_error_propagates_after_one_request(proxy_settings, status):
    models = []

    def handle(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(status)

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await client.chat_completions("specialist", [])

    assert error.value.response.status_code == status
    assert models == ["mock-specialist"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ReadTimeout])
async def test_gateway_connection_error_propagates_after_one_request(proxy_settings, failure):
    models = []

    def handle(request):
        models.append(json.loads(request.content)["model"])
        raise failure("gateway unavailable", request=request)

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(failure, match="gateway unavailable"):
            await client.chat_completions("distiller", [])

    assert models == ["mock-distiller"]


@pytest.mark.asyncio
async def test_invalid_success_response_raises_decoding_error(proxy_settings):
    models = []

    def handle(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, text="invalid JSON")

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.DecodingError):
            await client.chat_completions("specialist", [])

    assert models == ["mock-specialist"]


@pytest.mark.asyncio
async def test_shared_model_uses_aliases_for_routing_distillation_and_tool_calls(proxy_settings):
    models = []
    tool_calls = []

    @tool
    def read_calendar() -> str:
        """Read a fake calendar."""
        tool_calls.append("read")
        return "Calendar is clear."

    def completion(model, message, finish_reason):
        return httpx.Response(200, json={
            "id": "test-completion",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        })

    def tool_call(model, name, arguments):
        return completion(model, {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "offline-tool-call",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }],
        }, "tool_calls")

    def handle(request):
        body = json.loads(request.content)
        model = body["model"]
        models.append(model)
        if model == "mock-orchestrator":
            assert "tools" not in body
            assert "tool_choice" not in body
            plan = ContextPlan(task_type=TaskType.CALENDAR, sources=())
            return completion(model, {"role": "assistant", "content": plan.model_dump_json()}, "stop")
        if model == "mock-distiller":
            return completion(model, {"role": "assistant", "content": "Distilled."}, "stop")
        assert model == "mock-specialist"
        if any(message["role"] == "tool" for message in body["messages"]):
            return completion(model, {"role": "assistant", "content": "Calendar is clear."}, "stop")
        return tool_call(model, "read_calendar", {})

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        shared_model = ChatOpenAI(
            base_url=proxy_settings.litellm_base_url,
            api_key=proxy_settings.litellm_api_key.get_secret_value(),
            http_async_client=client,
            model="orchestrator",
            max_retries=0,
            use_responses_api=False,
        )
        classifier = Mock(classify=AsyncMock(return_value=None))
        router = StructuredRequestRouter(
            shared_model, classifier, registered_tasks=(TaskType.CALENDAR,)
        )
        plan = await router.route(RoutingContext(current_request="What's on my calendar?"))
        assert plan == ContextPlan(task_type=TaskType.CALENDAR, sources=())

        distilled = await shared_model.ainvoke("Compact this.", model="distiller")
        assert distilled.text == "Distilled."

        configuration = TaskConfiguration(
            model=shared_model,
            child=ModelRole.SPECIALIST,
            reviewer=ModelRole.REVIEWER,
            distiller=ModelRole.DISTILLER,
            child_temperature=0.3,
            distiller_temperature=0.3,
            system_prompt="Read the fake calendar.",
            open_tools=lambda: nullcontext(()),
            approved_tool_ids=("read_calendar",),
            workflow_policy=CalendarPolicy(),
        )
        child = ChildFactory().build(configuration, tools=[read_calendar])
        result = await child.ainvoke({"messages": [HumanMessage("Check the calendar.")]})
        assert result["messages"][-1].text == "Calendar is clear."

    assert models == [
        "mock-orchestrator",
        "mock-distiller",
        "mock-specialist",
        "mock-specialist",
    ]
    assert tool_calls == ["read"]
