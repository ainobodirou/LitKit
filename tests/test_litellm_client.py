import json
from contextlib import nullcontext

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from app.assistant.childfactory import ChildFactory
from app.assistant.models.graph import TaskConfiguration
from app.config import Settings
from app.context.models.context import ContextPlan, RoutingContext, TaskType
from app.llm.litellm_client import LiteLLMClient
from app.llm.structured_router import StructuredRequestRouter


@pytest.fixture
def proxy_settings():
    return Settings(
        _env_file=None,
        litellm_base_url="http://litellm.test/proxy/v1",
        litellm_api_key="test-virtual-key",
        telegram_bot_token="unused",
        google_oauth_credentials="unused.json",
        google_calendar_mcp_token_path="unused-token.json",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_type", "primary", "fallback"),
    [
        ("child", "litkit_specialist", "litkit_specialsit_fb"),
        ("orchestrator", "litkit_orcehstrator", "litkit_orcehstrator_fb"),
        ("distiller", "litkit_distiller", "litkit_distiller_fb"),
    ],
)
async def test_proxy_uses_virtual_key_and_ordered_aliases(
    proxy_settings, model_type, primary, fallback
):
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
        if body["model"] == primary:
            return httpx.Response(503)
        return httpx.Response(200, json={"model": body["model"]})

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        result = await client.chat_completions(model_type, messages, temperature=0.3)
        assert result["model"] == fallback
        assert not client.is_closed

    assert models == [primary, fallback]
    assert client.is_closed


@pytest.mark.asyncio
async def test_gateway_uses_alias_order_and_timeout_from_environment(proxy_settings, monkeypatch):
    monkeypatch.setenv("LITELLM_ORCHESTRATOR_MODELS", '["home-primary", "home-fallback"]')
    monkeypatch.setenv("LITELLM_TIMEOUT", "12.5")
    settings = Settings(
        _env_file=None,
        litellm_base_url=proxy_settings.litellm_base_url,
        litellm_api_key=proxy_settings.litellm_api_key,
        telegram_bot_token=proxy_settings.telegram_bot_token,
        google_oauth_credentials=proxy_settings.google_oauth_credentials,
        google_calendar_mcp_token_path=proxy_settings.google_calendar_mcp_token_path,
    )
    models = []

    def respond(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        assert request.extensions["timeout"]["read"] == 12.5
        if model == "home-primary":
            return httpx.Response(503)
        return httpx.Response(200, json={"model": model})

    async with LiteLLMClient(settings, transport=httpx.MockTransport(respond)) as client:
        assert await client.chat_completions("orchestrator", []) == {"model": "home-fallback"}

    assert models == ["home-primary", "home-fallback"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [408, 429, 500, 599, httpx.ConnectError, httpx.ReadTimeout])
async def test_transient_failures_advance_to_the_next_alias(proxy_settings, failure):
    models = []

    def handle(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == "litkit_distiller":
            if isinstance(failure, int):
                return httpx.Response(failure)
            raise failure("unavailable", request=request)
        return httpx.Response(200, json={"model": model})

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        result = await client.chat_completions("distiller", [])

    assert models == ["litkit_distiller", "litkit_distiller_fb"]
    assert result["model"] == "litkit_distiller_fb"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_non_transient_status_raises_without_fallback(proxy_settings, status):
    models = []

    def handle(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(status)

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await client.chat_completions("child", [])

    assert error.value.response.status_code == status
    assert models == ["litkit_specialist"]


@pytest.mark.asyncio
async def test_exhausted_aliases_raise_last_httpx_error(proxy_settings):
    models = []

    def handle(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == "litkit_specialist":
            return httpx.Response(503)
        raise httpx.ReadTimeout("fallback timed out", request=request)

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.ReadTimeout, match="fallback timed out"):
            await client.chat_completions("child", [])

    assert models == ["litkit_specialist", "litkit_specialsit_fb"]


@pytest.mark.asyncio
async def test_invalid_success_response_does_not_trigger_fallback(proxy_settings):
    models = []

    def handle(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, text="invalid JSON")

    async with LiteLLMClient(proxy_settings, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.DecodingError):
            await client.chat_completions("child", [])

    assert models == ["litkit_specialist"]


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
        if model in {"litkit_orcehstrator", "litkit_orcehstrator_fb"}:
            assert "tools" not in body
            assert "tool_choice" not in body
        if model == "litkit_orcehstrator":
            return httpx.Response(503)
        if model == "litkit_orcehstrator_fb":
            plan = ContextPlan(task_type=TaskType.CALENDAR, sources=())
            return completion(model, {"role": "assistant", "content": plan.model_dump_json()}, "stop")
        if model == "litkit_distiller":
            return completion(model, {"role": "assistant", "content": "Distilled."}, "stop")
        if any(message["role"] == "tool" for message in body["messages"]):
            return completion(model, {"role": "assistant", "content": "Calendar is clear."}, "stop")
        if model == "litkit_specialist":
            return httpx.Response(429)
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
        router = StructuredRequestRouter(shared_model, registered_tasks=(TaskType.CALENDAR,))
        plan = await router.route(RoutingContext(current_request="What's on my calendar?"))
        assert plan == ContextPlan(task_type=TaskType.CALENDAR, sources=())

        distilled = await shared_model.ainvoke("Compact this.", model="distiller")
        assert distilled.text == "Distilled."

        configuration = TaskConfiguration(
            model=shared_model,
            child_alias="child",
            review_alias="orchestrator",
            distiller_alias="distiller",
            child_temperature=0.3,
            distiller_temperature=0.3,
            system_prompt="Read the fake calendar.",
            open_tools=lambda: nullcontext(()),
            approved_tool_ids=("read_calendar",),
        )
        child = ChildFactory().build(configuration, tools=[read_calendar])
        result = await child.ainvoke({"messages": [HumanMessage("Check the calendar.")]})
        assert result["messages"][-1].text == "Calendar is clear."

    assert models == [
        "litkit_orcehstrator",
        "litkit_orcehstrator_fb",
        "litkit_distiller",
        "litkit_specialist",
        "litkit_specialsit_fb",
        "litkit_specialist",
    ]
    assert tool_calls == ["read"]
