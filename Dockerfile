
# ==========================================
# STAGE 1: Builder & Model Training
# ==========================================
FROM python:3.10-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

COPY data/ /app/data/
COPY training/ /app/training/
COPY params.yaml /app/params.yaml

RUN python training/train.py \
    --data-path data/raw/breast_cancer.csv \
    --output-dir models \
    --model-version v1.0

# ==========================================
# STAGE 2: Production Serving
# ==========================================
FROM python:3.10-slim AS runner

ARG MODEL_VERSION="v1.0"
ARG GIT_SHA="unknown"

ENV MODEL_VERSION=${MODEL_VERSION} \
    GIT_SHA=${GIT_SHA} \
    LOG_LEVEL="INFO" \
    MODEL_PATH="models/model.joblib" \
    DECISION_THRESHOLD="0.5" \
    PYTHONUNBUFFERED=1

LABEL org.opencontainers.image.version="${MODEL_VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}"

RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    useradd -m -u 1000 appuser

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

COPY --from=builder /app/models/model.joblib /app/models/model.joblib
COPY app /app/app

RUN chown -R appuser:appuser /app

USER appuser

# Hugging Face Spaces port
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["app.main:app", "--host", "0.0.0.0", "--port", "7860"]
