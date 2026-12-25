FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.9 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev && fraud-agent train
RUN useradd --no-create-home app
USER app
ENTRYPOINT ["fraud-agent"]
