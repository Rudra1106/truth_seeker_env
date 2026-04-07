# Dockerfile for Truth-Seeker's Sandbox OpenEnv Environment
#
# Build:
#   docker build -t truth-seeker-env:latest .
#
# Run:
#   docker run -p 8000:8000 \
#     -e PINECONE_API_KEY=your_key \
#     -e SERPER_API_KEY=your_key \
#     truth-seeker-env:latest
#
# Test:
#   curl -X POST http://localhost:8000/reset
#   curl http://localhost:8000/health

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the truth_seeker_env package (from build context root)
COPY . ./truth_seeker_env/

# Install openenv-core SDK first, then the truth_seeker_env package
# Using --no-cache-dir to keep image size minimal
RUN pip install --no-cache-dir \
    "openenv-core[core] @ git+https://github.com/meta-pytorch/OpenEnv.git@v0.2.3" \
    && pip install --no-cache-dir ./truth_seeker_env/

# Environment variables — API keys are injected at runtime via docker run -e
# or as HF Space secrets. Leave empty here.
ENV PYTHONUNBUFFERED=1
ENV ENABLE_WEB_INTERFACE=true
ENV DATASET_PATH=/app/truth_seeker_env/dataset/tasks.jsonl

# Optional: Pinecone and Serper keys (set via docker run -e or HF Space secrets)
ENV PINECONE_INDEX="truth-seeker"
ENV EMBEDDING_MODEL="all-MiniLM-L6-v2"

# Expose FastAPI port
EXPOSE 8000

# Health check — evaluator pings /health after docker run
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start server using the registered entry point
CMD ["uvicorn", "truth_seeker_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
