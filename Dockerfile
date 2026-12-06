FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    COLD_STORE_DB=/app/state/cold_store.db \
    COLD_SNAPSHOT_DIR=/app/state/receipts \
    PORT=8000

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/state/receipts

EXPOSE 8000

CMD ["python3", "-m", "icecream_chain_recall.server", "--listen", "0.0.0.0", "--port", "8000"]
