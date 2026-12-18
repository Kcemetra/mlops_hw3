FROM python:3.12-slim

COPY --from=astral/uv:0.14.0 /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_CONCURRENT_DOWNLOADS=24 \
    UV_HTTP_TIMEOUT=300

COPY pyproject.toml uv.lock README.md* ./
RUN uv sync --frozen --no-install-project

COPY nimbus ./nimbus
COPY conf ./conf
COPY prompts ./prompts
COPY data ./data
COPY tools ./tools
COPY tests ./tests

RUN uv sync --frozen

EXPOSE 8000 8001
