FROM python:3.12-slim

WORKDIR /app

COPY requirements-torch-cpu.txt requirements.txt ./

# CPU-only torch first (pinned), so the image doesn't carry the CUDA build.
RUN pip install --no-cache-dir -r requirements-torch-cpu.txt \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as a non-root user. The code stays owned by root (read-only for the
# app); only the vector cache (so embeddings can be rebuilt) and the Qdrant
# folder (built from the vectors on the first start) are writable.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/cache /app/data/qdrant \
    && chown -R app:app /app/data/cache /app/data/qdrant

USER app

EXPOSE 8000

CMD ["uvicorn", "berlin_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
