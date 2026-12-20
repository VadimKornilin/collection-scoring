import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.schema import Features


def load():
    client = mlflow.MlflowClient()
    item = client.get_model_version_by_alias(
        "collection_scoring", os.getenv("MODEL_ALIAS", "champion")
    )
    model = mlflow.sklearn.load_model(f"models:/collection_scoring/{item.version}")
    return (
        model,
        str(item.version),
        float(client.get_run(item.run_id).data.params["threshold"]),
    )


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.model, app.state.version, app.state.threshold = load()
    except Exception as exc:
        print("Registry unavailable:", type(exc).__name__, flush=True)
        app.state.model, app.state.version = None, None
    yield


app = FastAPI(lifespan=lifespan)


def monitor(app):
    async def middleware(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        start = time.perf_counter()
        state = scope.setdefault("state", {})
        rid = state["rid"] = uuid4().hex
        size = 0
        status = 500

        async def limited_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > 4096:
                raise HTTPException(413, "Payload too large")
            return message

        async def record_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"].append((b"x-request-id", rid.encode()))
            await send(message)

        try:
            await app(scope, limited_receive, record_status)
        finally:
            event = dict(
                timestamp=datetime.now(timezone.utc).isoformat(),
                request_id=rid,
                model_version=scope["app"].state.version,
                latency_ms=1000 * (time.perf_counter() - start),
                status=status,
                input_bytes=size,
                **state.get("result", {}),
            )
            print(json.dumps(event), flush=True)

    return middleware


app.add_middleware(monitor)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse(
        {"detail": "Expected 12 numeric features within schema limits"}, 422
    )


@app.get("/health")
@app.get("/version")
def status():
    ready = app.state.model is not None
    return JSONResponse(
        dict(ready=ready, model_version=app.state.version), 200 if ready else 503
    )


class Result(BaseModel):
    request_id: str
    probability: float
    prediction: int
    model_version: str


@app.post("/predict", response_model=Result)
def predict(data: Features, request: Request):
    if app.state.model is None:
        return status()
    start = time.perf_counter()
    p = float(app.state.model.predict_proba(pd.DataFrame([data.model_dump()]))[0, 1])
    request.state.result = dict(
        probability=p,
        prediction=int(p >= app.state.threshold),
        inference_ms=1000 * (time.perf_counter() - start),
    )
    return dict(
        request_id=request.state.rid,
        model_version=app.state.version,
        **request.state.result,
    )
