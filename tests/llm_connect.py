import asyncio

from app.config import get_settings
from app.llm.litellm_client import LiteLLMClient


async def main() -> None:
    async with LiteLLMClient(get_settings()) as client:
        response = await client.chat_completions(
            "orchestrator",
            [{"role": "user", "content": "Reply with exactly: LiteLLM connection successful"}],
        )
    print(response["choices"][0]["message"]["content"])

if __name__ == "__main__":
    asyncio.run(main())
