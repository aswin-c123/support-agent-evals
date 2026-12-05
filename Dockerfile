FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY service ./service
COPY routing ./routing
COPY evals ./evals
COPY prompts ./prompts
COPY config ./config
COPY data/retail ./data/retail
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA} PYTHONPATH=/app/src:/app
# Secrets (GEMINI_API_KEY, SERVICE_API_KEYS) come from the environment / .env at runtime, never the image.
RUN useradd -m app && mkdir -p /app/labels /app/.cache && chown -R app /app/labels /app/.cache /app/routing
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
