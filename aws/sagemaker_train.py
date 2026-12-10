"""Train and serve the PropVal champion using SageMaker's container contract."""

import argparse
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import ValidationError

from app.schemas import BatchRequest, PropertyRecord
from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS
from include.ml.train import train_model


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type):
    if content_type.split(";", 1)[0].strip() != "application/json":
        raise ValueError("Content-Type must be application/json")
    payload = json.loads(body)
    if isinstance(payload, dict) and "records" in payload:
        records = BatchRequest.model_validate(payload).records
    else:
        records = [PropertyRecord.model_validate(payload)]
    return pd.DataFrame([record.model_dump() for record in records], columns=FEATURE_COLUMNS)


def predict_fn(records, model):
    return {"predictions": [round(float(value), 4) for value in model.predict(records)]}


def output_fn(prediction, accept):
    if accept not in {"application/json", "*/*"}:
        raise ValueError("Accept must allow application/json")
    return json.dumps(prediction), "application/json"


def train():
    training = Path(os.getenv("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training"))
    evaluation = Path(os.getenv("SM_CHANNEL_EVALUATION", "/opt/ml/input/data/evaluation"))
    output = Path(os.getenv("SM_MODEL_DIR", "/opt/ml/model"))
    config = Path("/opt/ml/input/config/hyperparameters.json")
    hyperparameters = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    model_name = hyperparameters.get("model_name", "hist_gb")
    version = hyperparameters.get("model_version", "2.0.0")
    families = {"hist_gb": "HistGradientBoostingRegressor", "random_forest": "RandomForestRegressor"}

    parts = [pd.read_csv(training / name) for name in ("baseline_train.csv", "new_batch.csv")]
    merged = pd.concat(parts, ignore_index=True)
    with TemporaryDirectory() as directory:
        merged_path = Path(directory) / "training.csv"
        merged.to_csv(merged_path, index=False)
        model_path = train_model(merged_path, output / "model.joblib", model_name, random_state=42)
    evaluate_model(model_path, evaluation / "eval_holdout.csv", output / "metrics.json", version, families[model_name])


@asynccontextmanager
async def lifespan(app):
    app.state.model = model_fn(os.getenv("SM_MODEL_DIR", "/opt/ml/model"))
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
def ping():
    return Response(status_code=200)


@app.post("/invocations")
async def invocations(request: Request):
    try:
        records = input_fn(await request.body(), request.headers.get("content-type", ""))
        result, content_type = output_fn(
            predict_fn(records, request.app.state.model),
            request.headers.get("accept", "application/json"),
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(result, media_type=content_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "serve"])
    if parser.parse_args().command == "train":
        train()
    else:
        uvicorn.run(app, host="0.0.0.0", port=8080)
