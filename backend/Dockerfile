FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APEXWALL_DATA_DIR=/app/data \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

WORKDIR /app

# Install slim runtime dependencies ONLY (FastAPI + uvicorn + onnxruntime CPU + numpy — NO PyTorch!)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy self-contained backend code and V4 PINN ONNX + Hero Race JSON bundle
COPY app /app/app
COPY data /app/data

RUN adduser --disabled-password --gecos "" apexwall && chown -R apexwall:apexwall /app
USER apexwall

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/api/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8090", "--workers", "1"]
