# CUDA-ready PyTorch base (Python 3.11)
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn8-runtime

# Install uv (Astral) and basics
ENV UV_INSTALL_DIR=/usr/local/bin
RUN apt-get update && apt-get install -y curl git && rm -rf /var/lib/apt/lists/*  && curl -LsSf https://astral.sh/uv/install.sh | sh -s -- -y  && ln -s /root/.local/bin/uv ${UV_INSTALL_DIR}/uv

WORKDIR /app

# Copy dependency files first for layer caching
COPY pyproject.toml ./
# COPY uv.lock ./  # uncomment if you generate a lock locally

# Sync deps (creates .venv by default)
RUN uv sync --frozen --no-dev || uv sync --no-dev

# Ensure venv is active for subsequent RUN/CMD
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Copy source
COPY app ./app

# Default folders mounted via volumes at runtime
RUN mkdir -p /app/results /app/logs /app/data

# Expose TensorBoard default port (served by separate service; optional here)
EXPOSE 6006

# Healthcheck: CSV must exist after successful run
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5   CMD test -f /app/results/benchmark_results.csv || exit 1

# Entry point: run full suite
CMD ["python", "-m", "app.run"]
