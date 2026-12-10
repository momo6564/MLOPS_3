FROM python:3.12.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Create non-root user
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

COPY requirements-api.txt .
COPY airflow/requirements.txt ./airflow/requirements.txt
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ ./app/
COPY artifacts/champion/ ./artifacts/champion/

RUN mkdir -p /app/artifacts && chown -R appuser:appgroup /app
USER appuser

EXPOSE 8000

CMD ["python", "-m", "app.main"]
