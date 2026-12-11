# Build from repo root:  docker build -f backend/Dockerfile -t dermai-api .
# Add --build-arg WITH_ML=1 to include PyTorch (needed for model inference).
FROM python:3.12-slim
ARG WITH_ML=0
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/ml
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt backend/requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir timm; fi
COPY backend/app ./backend/app
COPY ml ./ml
RUN useradd -m app && mkdir -p /app/data && chown -R app /app
USER app
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
