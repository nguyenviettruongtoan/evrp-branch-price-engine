FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml setup.py README.md ./
COPY src/ ./src/
COPY experiments/ ./experiments/
COPY tests/ ./tests/
COPY reports/ ./reports/
COPY dashboard/ ./dashboard/

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel pybind11 && \
    python -m pip install --no-cache-dir --no-build-isolation -e ".[test]"

CMD ["sh", "-c", "python -c 'from evrp_bpc import CPP_AVAILABLE; assert CPP_AVAILABLE; print(\"CPP_AVAILABLE=True\")' && python -m pytest -v"]
