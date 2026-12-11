import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from app.config import InferenceSettings


class LiteLLMClient(httpx.AsyncClient):
    """Share a gateway connection pool and resolve model aliases at the HTTP boundary."""

    def __init__(
        self,
        settings: InferenceSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            base_url=settings.litellm_base_url,
            headers={"Authorization": f"Bearer {settings.litellm_api_key.get_secret_value()}"},
            timeout=settings.litellm_timeout,
            transport=transport,
        )
        self._aliases = {
            "orchestrator": settings.litellm_orchestrator_models,
            "child": settings.litellm_specialist_models,
            "distiller": settings.litellm_distiller_models,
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
        aliases = self._aliases.get(model_type, ()) if isinstance(model_type, str) else ()
        if not aliases:
            raise ValueError(f"No LiteLLM aliases configured for model type {model_type!r}.")

        headers = httpx.Headers(request.headers)
        headers.pop("content-length", None)

        def request_for(alias: str) -> httpx.Request:
            return httpx.Request(
                request.method,
                request.url,
                headers=headers,
                json={**payload, "model": alias},
                extensions=request.extensions.copy(),
            )

        for alias in aliases[:-1]:
            try:
                response = await super().send(request_for(alias), **kwargs)
            except (httpx.TimeoutException, httpx.NetworkError):
                continue

            status = response.status_code
            if status not in (408, 429) and not 500 <= status <= 599:
                return response
            await response.aclose()

        return await super().send(request_for(aliases[-1]), **kwargs)
