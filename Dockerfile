# DGAHunter inference API + Gradio UI (CPU). Build context must contain the serving models,
# produced by the DVC pipeline (`dvc pull models/baseline models/charlm` or `dvc repro`).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/app \
    MODEL_DIR=/app/models \
    LOG_DIR=/app/logs \
    MPLCONFIGDIR=/tmp/matplotlib \
    GRADIO_TEMP_DIR=/tmp/gradio \
    GRADIO_ANALYTICS_ENABLED=False \
    PRIMARY_MODEL=baseline \
    PORT=8000

WORKDIR /app
RUN useradd --create-home --uid 1000 app

# Dependencies first (cached layer); CPU-only torch keeps the image small
COPY requirements-serve.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
 && pip install -r requirements-serve.txt

COPY params.yaml ./
COPY src ./src
COPY monitoring/reference_features.csv ./monitoring/reference_features.csv
COPY models/baseline/model.joblib ./models/baseline/model.joblib
COPY models/charlm/model.pt ./models/charlm/model.pt

ARG GIT_SHA=dev
ENV GIT_SHA=${GIT_SHA}
RUN mkdir -p /app/logs && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-access-log"]
