# ──────────────────────────────────────────────────────────────────────────────
# DocuVision Dockerfile
# ──────────────────────────────────────────────────────────────────────────────
# Multi-stage build to keep the final image small.
# Stage 1: install heavy ML deps (PaddleOCR, PyTorch, transformers)
# Stage 2: copy app code and run uvicorn
# ──────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

# System deps needed to build Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    poppler-utils \
    git \
    curl \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy and install requirements first (leverages Docker layer cache)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    poppler-utils \
  && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.10 /usr/local/lib/python3.10
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

# Copy application source
COPY app/ ./app/
COPY mlflow_config.py .

# Create required directories
RUN mkdir -p uploads logs mlruns models

# Non-root user for security
RUN useradd -m -u 1000 docuvision && chown -R docuvision /app
USER docuvision

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Start uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "2", "--log-level", "info"]
