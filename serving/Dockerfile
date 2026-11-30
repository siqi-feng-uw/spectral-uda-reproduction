# Inference image. Build from the repository root (the image needs suda/models.py and suda/data.py):
#   docker build -f serving/Dockerfile -t vehicle-classifier:dev .
# The model is not baked in; mount any run folder at /model:
#   docker run --rm -p 8000:8000 -v "$PWD/runs_v2_fog/suda_mobilenet_v2_s2:/model:ro" vehicle-classifier:dev
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only PyTorch keeps the image far smaller than the default CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
COPY serving/requirements.txt serving/requirements.txt
RUN pip install -r serving/requirements.txt

COPY suda/__init__.py suda/models.py suda/data.py suda/
COPY serving/__init__.py serving/
COPY serving/app serving/app

RUN useradd --create-home --uid 1000 app
USER app

ENV MODEL_DIR=/model \
    DEVICE=cpu \
    PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"

CMD ["sh", "-c", "exec uvicorn serving.app.main:app --host 0.0.0.0 --port ${PORT}"]
