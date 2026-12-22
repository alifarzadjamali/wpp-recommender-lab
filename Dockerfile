FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

COPY data/__init__.py data/load.py data/demo.py data/
COPY models/ models/
COPY service/ service/

# Bake a demo bundle into the image so it starts without any external data.
RUN python -m service.build --source demo --output /app/artifacts/service \
    && useradd --create-home --uid 10001 app
USER app

ENV RECSYS_BUNDLE_DIR=/app/artifacts/service \
    HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python", "-m", "service"]
