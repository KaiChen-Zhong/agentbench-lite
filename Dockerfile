FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY tasks ./tasks

RUN pip install --no-cache-dir ".[cloud]"

EXPOSE 8080

CMD ["agentbench", "serve", "--host", "0.0.0.0", "--port", "8080"]
