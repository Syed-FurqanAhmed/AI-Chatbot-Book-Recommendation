FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user requirements-render.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-render.txt

COPY --chown=user:user app/ ./app/
COPY --chown=user:user scripts/download_model.py ./scripts/
COPY --chown=user:user static/ ./static/
COPY --chown=user:user data/vectors.npy data/books.json ./data/

USER user

RUN python scripts/download_model.py

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
