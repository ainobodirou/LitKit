import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from app.config import InferenceSettings
from app.llm.models import ModelRole


class LiteLLMClient(httpx.AsyncClient):
    """Share a gateway connection pool and resolve model aliases at the HTTP boundary."""

    def __init__(
        self,
        settings: InferenceSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        base_url = settings.litellm_base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        base_url = f"{base_url}/"
        super().__init__(
            base_url=base_url,
            headers={"Authorization": f"Bearer {settings.litellm_api_key.get_secret_value()}"},
            timeout=settings.litellm_timeout,
            transport=transport,
        )
        self._aliases = {
            ModelRole.ORCHESTRATOR: settings.litellm_orchestrator_model,
            ModelRole.SPECIALIST: settings.litellm_specialist_model,
            ModelRole.DISTILLER: settings.litellm_distiller_model,
            ModelRole.REVIEWER: settings.litellm_reviewer_model,
        }
        self._completion_url = self.base_url.join("chat/completions")

    async def chat_completions(
        self,
        model_type: str,
        messages: Sequence[Mapping[str, Any]],
        **options: Any,
    ) -> dict[str, Any]:
        response = await self.post(
            "chat/completions",
            json={**options, "model": model_type, "messages": list(messages)},
        )
        response.raise_for_status()
        try:
            result = response.json()
        except ValueError as error:
            raise httpx.DecodingError("Invalid LiteLLM JSON response.", request=response.request) from error
        if not isinstance(result, dict):
            raise httpx.DecodingError("Expected a LiteLLM response object.", request=response.request)
        return result

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        if request.method != "POST" or request.url.copy_with(query=None) != self._completion_url:
            return await super().send(request, **kwargs)

        payload = json.loads(await request.aread())
        model_type = payload.get("model")
        alias = self._aliases.get(model_type) if isinstance(model_type, str) else None
        if alias is None:
            raise ValueError(f"No LiteLLM alias configured for model type {model_type!r}.")

        headers = httpx.Headers(request.headers)
        headers.pop("content-length", None)
        resolved_request = httpx.Request(
            request.method,
            request.url,
            headers=headers,
            json={**payload, "model": alias},
            extensions=request.extensions.copy(),
        )
        return await super().send(resolved_request, **kwargs)
