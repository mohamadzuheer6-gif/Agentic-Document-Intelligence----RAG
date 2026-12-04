# Build from repository root:
#   docker build -f backend/Dockerfile .
FROM python:3.12-slim

WORKDIR /build
COPY backend /build/backend
WORKDIR /build/backend

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
  && pip install --no-cache-dir .

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
