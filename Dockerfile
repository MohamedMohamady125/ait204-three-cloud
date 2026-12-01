# API tier image (used by Railway; Render uses render.yaml's native Python).
FROM python:3.12-slim

WORKDIR /app

# CPU-only torch first: the default PyPI wheel drags in multi-GB CUDA deps.
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r api/requirements.txt

COPY shared/ shared/
COPY api/ api/
COPY db/ db/

ENV PYTHONUNBUFFERED=1
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
