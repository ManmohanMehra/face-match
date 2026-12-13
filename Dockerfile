# Multi-stage lightweight ONNX Runtime image for Face Match API & Streamlit UI
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS base

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# OpenCV headless needs minimal runtime shared libraries on Debian slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first for Docker layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra all --no-dev

COPY src ./src
COPY ui ./ui
COPY README.md ./
RUN uv sync --frozen --extra all --no-dev

EXPOSE 8000 8501

CMD ["uv", "run", "uvicorn", "face_match.api:app", "--host", "0.0.0.0", "--port", "8000"]
