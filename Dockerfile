# syntax=docker/dockerfile:1
#
# Playbook RAG in a container.
#
# The container runs the web interface (web.py) on port 5000. Crawls and index
# builds are run inside the running container with `docker exec`, and all
# crawled pages and indexes live in /app/data, which should be a volume so
# they survive the container being replaced. See "Running in Docker" in the
# README.
#
#   docker build -t playbook-rag .

ARG PYTHON_VERSION=3.14

# ---------------------------------------------------------------------------
# Stage 1: build the virtualenv from uv.lock
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS deps

# PyTorch is pulled in by sentence-transformers. The default PyPI build of it
# on Linux drags in the whole CUDA stack (several GB) for a GPU we won't have,
# so install the CPU-only build of the exact locked version instead.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /build
COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    set -eux; \
    uv export --frozen --no-hashes --no-emit-project --no-dev --no-annotate -o requirements.txt; \
    torch_version="$(sed -n 's/^torch==\([^ ;]*\).*/\1/p' requirements.txt)"; \
    test -n "$torch_version"; \
    # Everything except torch and the CUDA packages only it needs
    grep -vE '^(torch|triton|nvidia-|cuda-)' requirements.txt > requirements-cpu.txt; \
    uv venv /opt/venv; \
    uv pip install --python /opt/venv/bin/python --no-deps \
        --index-url "$TORCH_INDEX_URL" "torch==${torch_version}"; \
    # The export is already the complete locked set, so no resolving needed
    # (resolving would pull torch's CUDA dependencies straight back in).
    uv pip install --python /opt/venv/bin/python --no-deps -r requirements-cpu.txt; \
    uv pip check --python /opt/venv/bin/python

# ---------------------------------------------------------------------------
# Stage 2: runtime image
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim

ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf-cache \
    TOKENIZERS_PARALLELISM=false \
    ANONYMIZED_TELEMETRY=False

COPY --from=deps /opt/venv /opt/venv

# Bake the embedding model into the image so builds and questions don't
# download it at run time, then run offline against that copy.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && chmod -R a+rX "$HF_HOME"
ENV HF_HUB_OFFLINE=1

RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY --chown=app:app *.py ./
COPY --chown=app:app templates ./templates
RUN mkdir -p /app/data && chown app:app /app/data

USER app
VOLUME ["/app/data"]
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/', timeout=4)" || exit 1

# Extra arguments to `docker run` (e.g. --silo dxw-playbook) are passed to web.py.
ENTRYPOINT ["python", "web.py", "--host", "0.0.0.0", "--port", "5000"]
