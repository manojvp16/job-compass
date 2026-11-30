FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 COMPASS_DB=/app/data/compass.sqlite3
COPY requirements.txt .
RUN --mount=type=secret,id=pip_ca \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi \
    && pip install --no-cache-dir -r requirements.txt \
    && useradd --system --uid 10001 compass \
    && install -d -o compass -g compass /app/data
COPY --chown=compass:compass compass ./compass
COPY --chown=compass:compass fixtures ./fixtures
USER compass
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["sh", "-c", "python -m compass.ingest fixtures/jobs.json && exec python -m uvicorn compass.api:app --host 0.0.0.0 --port ${PORT:-8000}"]