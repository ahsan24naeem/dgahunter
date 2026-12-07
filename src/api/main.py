"""DGAHunter inference API.

Endpoints
  GET  /health              liveness + model status
  POST /predict             score one or many domains
  GET  /metrics             Prometheus metrics
  GET  /monitoring/summary  live stats over recent predictions
  POST /monitoring/drift    Evidently drift check of recent traffic vs. the training reference
  GET  /ui                  Gradio dashboard (when gradio is installed)

Run: uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, model_validator

from src.api import metrics as M
from src.serving.model_service import InvalidDomain, ModelService

API_VERSION = "2.0.0"
MAX_BATCH = int(os.environ.get("MAX_BATCH", "1000"))
LOG_DIR = Path(os.environ.get("LOG_DIR", "logs"))
RECENT = deque(maxlen=int(os.environ.get("MONITOR_WINDOW", "5000")))
STARTED = time.time()

# ---------------------------------------------------------------- structured logging (JSON lines)
log = logging.getLogger("dgahunter.api")
pred_log = logging.getLogger("dgahunter.predictions")


def _setup_logging() -> None:
    fmt = logging.Formatter("%(message)s")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(fmt)
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    if not pred_log.handlers:
        pred_log.setLevel(logging.INFO)
        pred_log.propagate = False
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(LOG_DIR / "predictions.jsonl")
            fh.setFormatter(fmt)
            pred_log.addHandler(fh)
        except OSError:  # read-only filesystem: stdout only
            pass
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        pred_log.addHandler(sh)


def _jlog(logger: logging.Logger, **kv) -> None:
    logger.info(json.dumps({"ts": round(time.time(), 3), **kv}, default=str))


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    app.state.service = ModelService.from_env()
    M.MODEL_READY.set(1 if app.state.service.ready else 0)
    _jlog(log, event="startup", version=API_VERSION, **app.state.service.info())
    yield


app = FastAPI(
    title="DGAHunter API",
    version=API_VERSION,
    description="Detects algorithmically generated (DGA) malware domains from raw characters.",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.perf_counter()
    route = request.scope.get("route")
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route") or route
        endpoint = getattr(route, "path", None) or ("/ui" if request.url.path.startswith("/ui") else "other")
        elapsed = time.perf_counter() - start
        M.REQUESTS.labels(request.method, endpoint, str(status)).inc()
        M.LATENCY.labels(request.method, endpoint).observe(elapsed)
        if status >= 400:
            M.ERRORS.labels(endpoint, "http_" + str(status)).inc()
        if endpoint not in ("/metrics", "/ui", "other"):
            _jlog(log, event="request", method=request.method, endpoint=endpoint, status=status,
                  latency_ms=round(elapsed * 1000, 2))


# ---------------------------------------------------------------- schemas
class PredictRequest(BaseModel):
    domain: str | None = Field(None, examples=["kqmfcxwztepl.ru"])
    domains: list[str] | None = Field(None, examples=[["google.com", "xjw9qk2h1vbz3.net"]])
    explain: bool = Field(False, description="Return per-character surprise from the char-LM")

    @model_validator(mode="after")
    def one_of(self):
        items = ([self.domain] if self.domain else []) + (self.domains or [])
        if not items:
            raise ValueError("send 'domain' or a non-empty 'domains' list")
        if len(items) > MAX_BATCH:
            raise ValueError(f"at most {MAX_BATCH} domains per request")
        return self

    def items(self) -> list[str]:
        return ([self.domain] if self.domain else []) + (self.domains or [])


def score(service: ModelService, domains: list[str], explain: bool, source: str) -> list[dict]:
    """Single scoring path shared by the API and the UI: predicts, logs, updates metrics."""
    preds = service.predict(domains, explain=explain)
    for p in preds:
        M.PREDICTIONS.labels(p["risk"], source).inc()
        M.DGA_PROB.observe(p["dga_probability"])
        M.DOMAIN_LEN.observe(len(p["text"]))
        if p["lm_log_perplexity"] is not None:
            M.LM_PPL.observe(p["lm_log_perplexity"])
        row = service.monitoring_row(p)
        RECENT.append(row)
        _jlog(pred_log, event="prediction", source=source, domain=p["normalised_domain"], risk=p["risk"],
              is_dga=p["is_dga"], model=p["model"], **row)
    return preds


# ---------------------------------------------------------------- endpoints
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui" if os.environ.get("ENABLE_UI", "1") == "1" else "/docs")


@app.get("/health")
def health(request: Request):
    svc: ModelService = request.app.state.service
    return {
        "status": "ok" if svc.ready else "degraded",
        "version": API_VERSION,
        "git_sha": os.environ.get("GIT_SHA", "dev"),
        "uptime_s": round(time.time() - STARTED, 1),
        "predictions_in_window": len(RECENT),
        **svc.info(),
    }


@app.post("/predict")
def predict(req: PredictRequest, request: Request):
    svc: ModelService = request.app.state.service
    if not svc.ready:
        M.ERRORS.labels("/predict", "model_not_loaded").inc()
        raise HTTPException(503, f"model not loaded: {svc.load_errors}")
    t0 = time.perf_counter()
    try:
        preds = score(svc, req.items(), req.explain, "api")
    except InvalidDomain as e:
        M.ERRORS.labels("/predict", "invalid_domain").inc()
        raise HTTPException(422, str(e)) from e
    return {"model": svc.primary, "count": len(preds), "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "predictions": preds}


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitoring/summary")
def monitoring_summary():
    if not RECENT:
        return {"window": 0}
    df = pd.DataFrame(list(RECENT))
    return {
        "window": len(df),
        "dga_rate": round(float((df["dga_probability"] >= 0.5).mean()), 4),
        "mean_dga_probability": round(float(df["dga_probability"].mean()), 4),
        "mean_lm_log_perplexity": round(float(df["lm_log_perplexity"].mean()), 4),
        "mean_text_length": round(float(df["text_length"].mean()), 2),
    }


@app.post("/monitoring/drift")
def drift_check(min_rows: int = 50):
    from src.monitoring.drift import REFERENCE_PATH, run_drift

    if len(RECENT) < min_rows:
        raise HTTPException(409, f"need at least {min_rows} recent predictions, have {len(RECENT)}")
    if not Path(REFERENCE_PATH).exists():
        raise HTTPException(503, f"reference data missing: {REFERENCE_PATH}")
    summary = run_drift(pd.DataFrame(list(RECENT)), out_dir=LOG_DIR / "drift", trigger=False)
    M.DRIFT_SHARE.set(summary["drift_share"])
    M.DRIFT_DETECTED.set(1 if summary["dataset_drift"] else 0)
    _jlog(log, event="drift_check", **{k: v for k, v in summary.items() if k != "drifted_features"})
    return summary


# ---------------------------------------------------------------- UI
if os.environ.get("ENABLE_UI", "1") == "1":
    try:
        import gradio as gr

        from src.api.ui import build_ui

        app = gr.mount_gradio_app(app, build_ui(lambda: app.state.service, score), path="/ui")
    except ImportError:  # API-only image
        pass
