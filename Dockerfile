FROM python:3.12-slim

WORKDIR /app

# Installed before copying source so source-only changes don't invalidate this layer.
# requirements-api.txt (not the full requirements.txt) - the serving image doesn't need
# dvc/dvc-s3/matplotlib, which otherwise roughly double the image size.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Only what the API needs at runtime: serving code + the DVC-tracked local-fallback
# model artifacts. Not copied: data/, notebooks/, .dvc/, tests/, monitoring/ pipeline code.
COPY src/churn/__init__.py ./src/churn/__init__.py
COPY src/churn/config.py ./src/churn/config.py
COPY src/churn/api ./src/churn/api
COPY src/churn/models ./src/churn/models
COPY src/churn/features ./src/churn/features
COPY params.yaml .
COPY models/ ./models/

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "churn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
