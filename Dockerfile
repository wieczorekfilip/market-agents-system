FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app

COPY pyproject.toml README.md ./
COPY market_agents ./market_agents
RUN pip install --no-cache-dir ".[pdf]"

COPY config.example.yaml ./config.yaml
RUN useradd --create-home app && mkdir -p /app/data /app/reports && chown -R app /app
USER app
VOLUME ["/app/data", "/app/reports"]
EXPOSE 8000

HEALTHCHECK --interval=60s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/status', timeout=4).status in (200,401) else 1)" || exit 1

CMD ["market-agents", "serve", "--host", "0.0.0.0", "--port", "8000"]
