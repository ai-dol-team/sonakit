# syntax=docker/dockerfile:1.7

ARG PYTHON_VERSION=3.11
ARG UV_VERSION=0.11.6

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim AS models

COPY scripts/download_nudity_model.py /scripts/download_nudity_model.py
RUN python /scripts/download_nudity_model.py --output /models/640m.onnx

COPY scripts/download_age_models.py /scripts/download_age_models.py
COPY vendor/mivolo-runtime/mivolo /vendor/mivolo-runtime/mivolo
COPY vendor/mivolo-runtime/mivolo_v2 /vendor/mivolo-runtime/mivolo_v2
COPY src/sonakit/capabilities/image_minor_detection/assets/manifest.json /models/age-manifest.json
RUN python /scripts/download_age_models.py --manifest /models/age-manifest.json --output /models/age

FROM python:${PYTHON_VERSION}-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libfreetype6-dev \
        libjpeg62-turbo-dev \
        liblcms2-dev \
        libpng-dev \
        libraqm-dev \
        libwebp-dev \
        pkg-config \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md ./
COPY vendor ./vendor

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group model-export --no-install-project --no-binary-package pillow

COPY src ./src
COPY --from=models /models/640m.onnx ./src/sonakit/capabilities/image_nudity/assets/640m.onnx
COPY --from=models /models/age/ ./src/sonakit/capabilities/image_minor_detection/assets/

COPY scripts/export_minor_detector.py /scripts/export_minor_detector.py
RUN --network=none /app/.venv/bin/python /scripts/export_minor_detector.py \
    --directory /app/src/sonakit/capabilities/image_minor_detection/assets \
    --manifest /app/src/sonakit/capabilities/image_minor_detection/assets/manifest.json

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --no-binary-package pillow

# Verify that the installed application includes the default model for offline inference.
RUN /app/.venv/bin/python -c "from importlib.resources import files; assert files('sonakit').joinpath('capabilities/image_nudity/assets/640m.onnx').is_file()"
RUN --network=none /app/.venv/bin/python -c "from sonakit.capabilities.image_minor_detection.service import validate_runtime; validate_runtime()"


FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin:${PATH} \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TRANSFORMERS_OFFLINE=1 \
    GUNICORN_TIMEOUT=120

WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libfribidi0 \
        libharfbuzz0b \
        libjpeg62-turbo \
        liblcms2-2 \
        libwebp7 \
        libwebpdemux2 \
        libwebpmux3 \
        libraqm0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 sonakit \
    && useradd --system --uid 10001 --gid sonakit --home-dir /app --shell /usr/sbin/nologin sonakit

COPY --from=builder --chown=sonakit:sonakit /app/.venv /app/.venv

USER sonakit

# Validate native runtime dependencies and packaged weights in the final image too.
RUN --network=none python -c "from pillow_heif import libheif_info; info = libheif_info(); assert info['libheif'] == '1.23.7' and 'libde265' in info['decoders']; from sonakit.capabilities.image_minor_detection.service import validate_runtime; validate_runtime()"

EXPOSE 62793

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:62793/api/v1/health', timeout=3).read()"]

CMD ["sh", "-c", "exec gunicorn sonakit.app:app --bind 0.0.0.0:62793 --workers 1 --worker-class uvicorn.workers.UvicornWorker --timeout ${GUNICORN_TIMEOUT} --access-logfile - --error-logfile -"]
