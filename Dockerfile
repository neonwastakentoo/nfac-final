FROM python:3.12-slim

WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock .python-version README.md ./
COPY src ./src
COPY skills ./skills
COPY data/fixtures ./data/fixtures
COPY evals ./evals
COPY scripts ./scripts

RUN uv sync --frozen --no-dev

ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000

CMD ["uv", "run", "uvicorn", "invoiceguard.web:app", "--host", "0.0.0.0", "--port", "8000"]
