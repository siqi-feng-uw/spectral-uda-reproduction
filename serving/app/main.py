"""FastAPI inference service for the vehicle classifier.

Configuration (environment variables):
    MODEL_DIR       run folder containing best.pt and config.json (required)
    DEVICE          cpu (default) | cuda | mps
    MAX_UPLOAD_MB   reject larger uploads with 413 (default 10)
    TOP_K           number of classes returned (default 3)
    TORCH_NUM_THREADS  PyTorch intra-op threads, set once at model load (default 1, chosen by load
                    test, see serving/README.md "Thread count"); "auto" = PyTorch default (one per core)

Run locally:
    MODEL_DIR=runs_fog/baseline_mobilenet_v2_s2 python3 -m uvicorn serving.app.main:app --port 8000
"""
from __future__ import annotations

import logging
import os
import platform
import socket
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from .predictor import InvalidImage, Predictor

# Chosen by load test (serving/README.md, "Thread count"): 1 thread had the best p50/p95 and throughput
# at concurrency 1, 4 and 16, and it is the only setting that is safe for concurrent requests on the
# Linux arm64 PyTorch 2.8 build (more threads + oneDNN corrupted memory there).
DEFAULT_TORCH_THREADS = 1
log = logging.getLogger("uvicorn.error")


def torch_threads_from_env() -> int | None:
    raw = os.environ.get("TORCH_NUM_THREADS", "").strip().lower()
    if raw == "":
        return DEFAULT_TORCH_THREADS
    if raw == "auto":
        return None
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"TORCH_NUM_THREADS must be a positive integer or 'auto', got {raw!r}") from None
    if n < 1:
        raise ValueError(f"TORCH_NUM_THREADS must be >= 1, got {n}")
    return n


def create_app(model_dir: str | None = None, device: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_dir or os.environ.get("MODEL_DIR")
        if not path:
            raise RuntimeError("MODEL_DIR is not set")
        # Load once at startup; a broken model makes the process fail fast instead of serving errors.
        threads = torch_threads_from_env()
        linux_arm64 = platform.system() == "Linux" and platform.machine() in ("aarch64", "arm64")
        if (threads is None or threads > 1) and linux_arm64:
            log.warning("TORCH_NUM_THREADS=%s on Linux arm64: concurrent requests crashed with memory corruption "
                        "in testing (PyTorch 2.8 + oneDNN); use 1. See serving/README.md.", threads or "auto")
        app.state.predictor = Predictor(path, device or os.environ.get("DEVICE", "cpu"), num_threads=threads)
        yield

    app = FastAPI(title="Vehicle classifier", version="0.1.0", lifespan=lifespan)
    served_by = socket.gethostname()   # the pod name in Kubernetes

    @app.middleware("http")
    async def add_served_by(request: Request, call_next):
        """Tag every response with the replica that produced it (used to check multi-replica runs)."""
        response = await call_next(request)
        response.headers["X-Served-By"] = served_by
        return response

    max_bytes = int(float(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
    top_k = int(os.environ.get("TOP_K", "3"))

    @app.get("/health")
    def health():
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        """Readiness: the model is loaded."""
        if getattr(request.app.state, "predictor", None) is None:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready"}

    @app.get("/info")
    def info(request: Request):
        return request.app.state.predictor.info()

    # Sync handler: FastAPI runs it in a thread pool, so CPU-bound inference does not block the event loop.
    @app.post("/predict")
    def predict(request: Request, file: UploadFile = File(...)):
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"file larger than {max_bytes} bytes")
        if not data:
            raise HTTPException(400, "empty file")
        try:
            return request.app.state.predictor.predict(data, top_k=top_k)
        except InvalidImage as e:
            raise HTTPException(400, str(e)) from e

    return app


app = create_app()
