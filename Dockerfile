# The router as an HTTP service. Mount a trained artifact (routecal train) at /models/router.joblib.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=4 ROUTECAL_MODEL=/models/router.joblib

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only torch for the sentence embeddings, from PyTorch's own index (the default wheel bundles CUDA)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[embed]"

RUN useradd --create-home routecal
USER routecal
EXPOSE 8000
CMD ["uvicorn", "routecal.api:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
