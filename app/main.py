from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.model import InvalidInput, TicketClassifier
from app.settings import Settings, get_settings, resolve_version

logger = logging.getLogger("ticket_router")


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=10_000, examples=["Списали деньги дважды за поездку"])


class PredictResponse(BaseModel):
    request_id: str
    label: str
    confidence: float
    needs_review: bool
    model_version: str
    registry_version: int | None
    run_id: str | None


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    detail: str


class RequestLog:
    def __init__(self, settings: Settings):
        self.path = settings.log_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        logger.info(line)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    version = resolve_version(settings)
    app.state.settings = settings
    app.state.classifier = TicketClassifier.load(settings.models_dir / version)
    app.state.request_log = RequestLog(settings)
    yield


app = FastAPI(title="Support ticket router", version="1.0.0", lifespan=lifespan)


def _version_info(clf: TicketClassifier) -> dict:
    meta = clf.meta
    return {
        "model_version": clf.version,
        "registry_name": meta.get("registry_name"),
        "registry_version": meta.get("registry_version"),
        "run_id": meta.get("run_id"),
        "model_sha256": meta.get("model_sha256"),
        "data_version": meta.get("data_version"),
        "eval_version": meta.get("eval_version"),
        "macro_f1": meta.get("macro_f1"),
        "git_commit": meta.get("git_commit"),
        "published_at": meta.get("published_at"),
    }


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    request.state.log_extra = {}
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        clf = getattr(request.app.state, "classifier", None)
        request.app.state.request_log.write({
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": status,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "model_version": clf.version if clf else None,
            "run_id": clf.meta.get("run_id") if clf else None,
            **request.state.log_extra,
        })


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    request.state.log_extra["error"] = "invalid_request"
    return JSONResponse(status_code=422, content={
        "request_id": request.state.request_id, "error": "invalid_request",
        "detail": "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()),
    })


@app.get("/health")
def health(request: Request):
    clf: TicketClassifier = request.app.state.classifier
    return {"status": "ok", "model_version": clf.version}


@app.get("/version")
def version(request: Request):
    return _version_info(request.app.state.classifier)


@app.post("/predict", response_model=PredictResponse, responses={422: {"model": ErrorResponse}})
def predict(body: PredictRequest, request: Request):
    clf: TicketClassifier = request.app.state.classifier
    extra = request.state.log_extra
    extra["text_len"] = len(body.text)
    extra["text_sha256"] = hashlib.sha256(body.text.encode("utf-8")).hexdigest()[:12]
    try:
        pred = clf.predict(body.text)
    except InvalidInput as e:
        extra["error"] = str(e)
        return JSONResponse(status_code=422, content={
            "request_id": request.state.request_id, "error": str(e),
            "detail": f"{e.detail}; модель не вызывалась",
        })
    needs_review = pred.confidence < request.app.state.settings.review_threshold
    extra.update(label=pred.label, confidence=pred.confidence, needs_review=needs_review)
    return PredictResponse(request_id=request.state.request_id, label=pred.label,
                           confidence=pred.confidence, needs_review=needs_review,
                           model_version=clf.version,
                           registry_version=clf.meta.get("registry_version"),
                           run_id=clf.meta.get("run_id"))
