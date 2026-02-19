# AutoScanAI Docker Image
# Multi-stage build for optimized production deployment
#
# Build: docker build -t autoscanai:latest .
# Run:   docker run -p 8501:8501 autoscanai:latest
#
# For GPU support, use NVIDIA Container Toolkit:
#   docker run --gpus all -p 8501:8501 autoscanai:latest

# ============================================================================
# Stage 1: Base image with Python and system dependencies
# ============================================================================
FROM python:3.10-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash autoscan
WORKDIR /app

# ============================================================================
# Stage 2: Dependencies installation
# ============================================================================
FROM base as dependencies

# Copy requirements first for better caching
COPY requirements.txt requirements-docker.txt* ./

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt && \
    # Install additional production dependencies
    pip install \
        streamlit>=1.28.0 \
        flask>=2.3.0 \
        gunicorn>=21.0.0 \
        pydicom>=2.4.0 \
        python-multipart>=0.0.6 \
        watchdog>=3.0.0

# ============================================================================
# Stage 3: Production image
# ============================================================================
FROM dependencies as production

# Copy application code
COPY --chown=autoscan:autoscan . /app/

# Create necessary directories
RUN mkdir -p /app/uploads /app/results /app/models && \
    chown -R autoscan:autoscan /app

# Switch to non-root user
USER autoscan

# Expose ports
# 8501 - Streamlit
# 5000 - Flask API
EXPOSE 8501 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command: Run Streamlit app
CMD ["streamlit", "run", "app_streamlit.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]

# ============================================================================
# Stage 4: Development image (optional)
# ============================================================================
FROM production as development

USER root

# Install development dependencies
RUN pip install \
    pytest>=7.0.0 \
    pytest-cov>=4.0.0 \
    black>=23.0.0 \
    isort>=5.12.0 \
    flake8>=6.0.0 \
    mypy>=1.0.0 \
    jupyter>=1.0.0 \
    ipython>=8.0.0

USER autoscan

# Override command for development
CMD ["bash"]

# ============================================================================
# Stage 5: GPU-enabled image
# ============================================================================
FROM nvidia/cuda:11.8-cudnn8-runtime-ubuntu22.04 as gpu-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Install Python and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    build-essential \
    curl \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

# Create non-root user
RUN useradd --create-home --shell /bin/bash autoscan
WORKDIR /app

# Copy requirements
COPY requirements.txt ./

# Install dependencies with CUDA support
RUN pip install --upgrade pip setuptools wheel && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 && \
    pip install -r requirements.txt && \
    pip install \
        streamlit>=1.28.0 \
        flask>=2.3.0 \
        gunicorn>=21.0.0 \
        pydicom>=2.4.0

# Copy application
COPY --chown=autoscan:autoscan . /app/

# Create directories
RUN mkdir -p /app/uploads /app/results /app/models && \
    chown -R autoscan:autoscan /app

USER autoscan

EXPOSE 8501 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app_streamlit.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
