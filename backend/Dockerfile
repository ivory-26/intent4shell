# Production backend image (ONNX Runtime + Rust tokenizers; NO torch/transformers).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ARTIFACTS_DIR=/artifacts \
    CONTRACTS_DIR=/contracts \
    SQLITE_PATH=/app/data/feedback.db

WORKDIR /app

COPY requirements.prod.txt /app/backend/requirements.prod.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.prod.txt

RUN groupadd --system app && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /artifacts /contracts \
    && chown -R app:app /app

COPY --chown=app:app __init__.py /app/backend/__init__.py
COPY --chown=app:app app /app/backend/app

USER app

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
