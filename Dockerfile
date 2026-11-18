FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.0 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/mentor-venv \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/mentor-venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project

COPY mentor ./mentor
COPY config.yaml ./config.yaml

ENTRYPOINT ["python", "-m", "mentor"]
CMD ["--help"]
