# ---- Fitness Tracker: API + demo image ---------------------------------------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dependencies first -> cached layer when only code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY config.yaml pyproject.toml ./
COPY src ./src
COPY api ./api
COPY app ./app
COPY data/raw ./data/raw

# Reproducible build: the model is trained from raw data inside the image (~2 min),
# so the image never depends on an artifact sitting on someone's laptop.
RUN python -m src.pipeline.run_pipeline

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
