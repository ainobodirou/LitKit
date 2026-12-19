import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from app import routing_harness
from app.config import RoutingSettings


@pytest.mark.asyncio
async def test_harness_checks_services_and_routes_telegram_messages(monkeypatch):
    settings = RoutingSettings(
        _env_file=None,
        litellm_base_url="https://gateway.test/v1",
        litellm_api_key="test-key",
        telegram_bot_token="123456:offline-test",
        telegram_owner_user_id=1,
    )
    model = Mock(
        ainvoke=AsyncMock(return_value=AIMessage('{"task_type":"calendar","sources":[]}'))
    )
    classifier = Mock(classify=AsyncMock(return_value=None))
    started = asyncio.Event()
    telegram = Mock(start=AsyncMock(side_effect=started.set), stop=AsyncMock())
    create_application = Mock()

    @asynccontextmanager
    async def open_clients(_settings):
        yield model, classifier
        telegram.stop.assert_awaited_once()

    monkeypatch.setattr(routing_harness, "open_routing_clients", open_clients)
    monkeypatch.setattr(routing_harness, "create_application", create_application)
    monkeypatch.setattr(routing_harness, "TelegramBotService", Mock(return_value=telegram))

    task = asyncio.create_task(routing_harness.run_routing_harness(settings))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        classifier.classify.assert_awaited_once()
        model.ainvoke.assert_awaited_once()
        options = create_application.call_args.kwargs
        assert options["owner_user_id"] == 1
        reply = await options["assistant"].respond(
            user_id="1", conversation_id="1", text="What is on my calendar?"
        )
        assert reply == "Route: calendar\nContext hints: none"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
