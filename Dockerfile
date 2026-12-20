ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GENFILLX_CACHE_DIR=/app/hf_cache

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src

ARG EXTRAS=
RUN python -m pip install --upgrade pip && \
    if [ -n "${EXTRAS}" ]; then pip install ".[${EXTRAS}]"; else pip install .; fi

RUN useradd --create-home --shell /bin/bash genfillx && \
    mkdir -p /app/hf_cache && \
    chown -R genfillx:genfillx /app

USER genfillx

EXPOSE 8000

CMD ["uvicorn", "genfillx.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
