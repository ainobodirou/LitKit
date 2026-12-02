import logging

from fastapi import FastAPI

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s |"
        "%(name)s | %(message)s"
    ),
)

app = FastAPI(title="LitKit", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
    }
