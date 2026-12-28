FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements.txt requirements-harness.txt ./
RUN python -m pip install --no-cache-dir -r requirements-harness.txt && python -m pip check

COPY app ./app
COPY scripts ./scripts

CMD ["python", "-m", "app.main"]
