# Flower classifier web app (FastAPI + TensorFlow CPU).
#
#   docker build -t <dockerhub-user>/flower-classifier:latest --build-arg MODEL_VERSION=$(git rev-parse --short HEAD) .
#   docker run --rm -p 8000:8000 <dockerhub-user>/flower-classifier:latest
#
# The trained model (models/ from `dvc repro` or `dvc pull`) is baked into the image, so the
# image is self-contained: one image = one code version + one model version.

# ---- build stage: install the dependencies in a virtual environment ----------------------------
FROM python:3.15-slim AS build

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copied on its own first, so this slow layer is reused as long as the requirements don't change.
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt

# ---- runtime stage: only the venv, the code and the model ---------------------------------------
FROM python:3.15-slim

ARG MODEL_VERSION=local
LABEL org.opencontainers.image.title="flower-classifier" \
      org.opencontainers.image.description="Upload a flower photo and get the predicted flower type" \
      org.opencontainers.image.revision="${MODEL_VERSION}"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    HOST=0.0.0.0 \
    PORT=8000 \
    MODEL_VERSION=${MODEL_VERSION}

# Run as an unprivileged user, not root.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=build /opt/venv /opt/venv
COPY conf/web/ conf/web/
COPY models/flower_model.keras models/class_names.json models/metrics.json models/
COPY src/flower_classifier/ src/flower_classifier/

USER app
EXPOSE 8000

# Docker marks the container unhealthy when /health stops answering (loading TensorFlow takes a while).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["python", "-m", "flower_classifier.flower_web"]
