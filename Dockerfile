# Retail Intelligence API: serves precomputed predictions (data/predictions) with FastAPI.
# Build:  docker build -t retail-intel-api .
# Run:    docker run -p 8000:8000 retail-intel-api      -> http://localhost:8000/docs
# The image holds ONLY the serving stack (FastAPI, pandas, pyarrow, lightgbm): no MLflow/sklearn.
# Batch predictions come from `python -m ml.scoring.batch`; lightgbm is here only so the what-if
# simulator (D31) can re-score the exported CLV booster on demand.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PREDICTIONS_DIR=/app/data/predictions

WORKDIR /app

# LightGBM's compiled library links against OpenMP (libgomp), which the slim image doesn't ship:
# without it `import lightgbm` fails with "libgomp.so.1: cannot open shared object file".
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Dependencies first: this layer is cached until requirements.txt changes (fast rebuilds).
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Application code + the batch outputs it serves (an immutable "prediction snapshot").
COPY backend/ backend/
COPY data/predictions/ data/predictions/

# Run as a non-root user: a compromised process can't modify the image's files.
RUN useradd --create-home --uid 10001 api && chown -R api /app
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')" || exit 1
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
