# Container for the FastAPI fraud service.
# Build:  docker build -t fraud-api .
# Run:    docker run --rm -p 8000:8000 fraud-api   -> http://localhost:8000/docs

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# LightGBM needs the OpenMP runtime, which slim images do not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is cached and only rebuilt when
# requirements-api.txt changes, so code edits rebuild in seconds.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY fraud_app/ fraud_app/
COPY model_artifacts/ model_artifacts/

# Do not run as root inside the container.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "fraud_app.api:app", "--host", "0.0.0.0", "--port", "8000"]