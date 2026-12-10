from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from threading import Lock
from time import perf_counter

import boto3
import joblib
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from threadpoolctl import threadpool_limits

from app.schemas import BatchPrediction, BatchRequest, BatchSummary, Prediction, PropertyRecord

logger = logging.getLogger(__name__)
FEATURE_NAMES = list(PropertyRecord.model_fields)


class ServingState:
    def __init__(self) -> None:
        self.model_path = Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"))
        self.metadata_path = Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"))
        self.batch_stats_path = Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"))
        self.log_path = Path(os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"))
        self.mode = os.getenv("INFERENCE_MODE", "local")
        if self.mode not in {"local", "sagemaker"}:
            raise ValueError("INFERENCE_MODE must be local or sagemaker")
        self.endpoint = os.getenv("SAGEMAKER_ENDPOINT_NAME")
        self.runtime = None
        if self.mode == "sagemaker":
            region = os.getenv("AWS_REGION")
            if not self.endpoint or not region:
                raise ValueError("SAGEMAKER_ENDPOINT_NAME and AWS_REGION are required in sagemaker mode")
            self.runtime = boto3.client("sagemaker-runtime", region_name=region)

        self.reload_lock = Lock()
        self.audit_lock = Lock()
        self.champion = self.load_champion()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.touch(exist_ok=True)
        self.audit_start = self.log_path.stat().st_size

    def load_champion(self):
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        for key in ("model_version", "model_family", "feature_names", "rmse", "mae", "r2"):
            if key not in metadata:
                raise ValueError(f"Champion metadata is missing {key}")
        if metadata["feature_names"] != FEATURE_NAMES:
            raise ValueError("Champion metadata feature order does not match the API schema")
        model = joblib.load(self.model_path)
        if list(model.feature_names_in_) != FEATURE_NAMES:
            raise ValueError("Champion model feature order does not match the API schema")
        return model, metadata

    def predict(self, model, records: list[PropertyRecord]) -> list[float]:
        rows = [record.model_dump() for record in records]
        if self.runtime is None:
            predictions = model.predict(pd.DataFrame(rows, columns=FEATURE_NAMES))
        else:
            try:
                response = self.runtime.invoke_endpoint(
                    EndpointName=self.endpoint,
                    Body=json.dumps({"records": rows}),
                    ContentType="application/json",
                    Accept="application/json",
                )
                with response["Body"] as body:
                    predictions = json.load(body)["predictions"]
                if len(predictions) != len(records):
                    raise ValueError("Unexpected SageMaker prediction count")
            except (BotoCoreError, ClientError, ValueError, KeyError, TypeError) as exc:
                logger.exception("SageMaker inference failed")
                raise HTTPException(status_code=502, detail="SageMaker inference failed") from exc
        return [round(float(value), 4) for value in predictions]

    def append_audit(self, latency_ms: float, model_version: str, **prediction) -> None:
        entry = dict(
            timestamp=datetime.now(timezone.utc).isoformat(),
            latency_ms=latency_ms,
            model_version=model_version,
            **prediction,
        )
        with self.audit_lock, self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")

    def audit_stats(self) -> dict:
        count = 0
        requests = 0
        latency_sum = 0.0
        with self.audit_lock, self.log_path.open("rb") as log:
            log.seek(self.audit_start)
            for line in log:
                event = json.loads(line)
                count += event.get("batch_size", 1)
                requests += 1
                latency_sum += event["latency_ms"]
        return {
            "total_predictions_served": count,
            "mean_response_latency_ms": round(latency_sum / requests, 2) if requests else 0.0,
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    with threadpool_limits(limits=2):
        try:
            app.state.serving = ServingState()
        except Exception:
            logger.exception("Cannot start PropVal. Check the champion model, metadata, and service configuration.")
            raise
        yield


app = FastAPI(title="PropVal Analytics", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    details = [
        {key: error[key] for key in ("type", "loc", "msg")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/health")
def health():
    _, metadata = app.state.serving.champion
    return {"status": "ok", "model_loaded": True, "model_version": metadata["model_version"]}


@app.post("/predict")
def predict(record: PropertyRecord, background: BackgroundTasks) -> Prediction:
    start = perf_counter()
    state = app.state.serving
    model, metadata = state.champion
    value = state.predict(model, [record])[0]
    version = metadata["model_version"]
    latency = round((perf_counter() - start) * 1000, 2)
    background.add_task(state.append_audit, latency, version, predicted_median_value=value)
    return Prediction(
        predicted_median_value=value, model_version=version,
        latency_ms=latency, inference_source=state.mode,
    )


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest, background: BackgroundTasks) -> BatchPrediction:
    start = perf_counter()
    state = app.state.serving
    model, metadata = state.champion
    values = state.predict(model, batch.records)
    summary = BatchSummary(count=len(values), mean=round(mean(values), 4), min=min(values), max=max(values))
    version = metadata["model_version"]
    latency = round((perf_counter() - start) * 1000, 2)
    background.add_task(state.append_audit, latency, version, batch_size=len(values))
    return BatchPrediction(
        predictions=values, summary=summary, model_version=version,
        latency_ms=latency, inference_source=state.mode,
    )


@app.get("/model/info")
def model_info():
    _, metadata = app.state.serving.champion
    info = {key: metadata[key] for key in ("model_version", "model_family", "feature_names", "rmse", "mae", "r2")}
    return {**info, "promoted_at": metadata.get("promoted_at")}


@app.get("/stats")
def stats():
    state = app.state.serving
    try:
        batch_stats = json.loads(state.batch_stats_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        batch_stats = None
    except (OSError, ValueError) as exc:
        logger.exception("Could not read batch monitoring statistics")
        raise HTTPException(status_code=503, detail="Batch monitoring statistics unavailable") from exc
    return {**state.audit_stats(), "batch_stats": batch_stats}


@app.post("/model/reload")
def reload_model():
    state = app.state.serving
    with state.reload_lock:
        previous = state.champion[1]["model_version"]
        try:
            updated = state.load_champion()
        except Exception as exc:
            logger.exception("Could not reload the champion")
            raise HTTPException(status_code=503, detail="Champion reload failed") from exc
        state.champion = updated
    return {"previous_model_version": previous, "model_version": updated[1]["model_version"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"), port=int(os.getenv("API_PORT", "8000")))
