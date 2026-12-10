"""
DAG 2: Scheduled Batch Inference and Monitoring Summary
=======================================================
Runs every 6 hours, validates champion artifacts and incoming_scoring.csv,
scores all rows, and fans out in parallel to save timestamped predictions
and compute monitoring statistics for FastAPI /stats.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

from airflow.sdk import dag, get_current_context, task

from include.ml.pipeline_helpers import (
    check_batch_inputs,
    compute_monitoring_summary,
    run_batch_scoring,
    save_batch_predictions_file,
)

BASE_DIR = Path("/usr/local/airflow")
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
TMP_DIR = ARTIFACTS_DIR / "tmp"


@dag(
    dag_id="batch_scoring_pipeline",
    description="Scheduled batch inference and monitoring summary for PropVal.",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=20),
    },
    tags=["propval", "batch-scoring", "monitoring"],
)
def batch_scoring_pipeline() -> None:
    @task
    def check_inputs_and_model() -> Dict[str, Any]:
        """Confirm champion artifacts and incoming_scoring.csv exist and pass schema checks."""
        return check_batch_inputs(
            model_path=CHAMPION_DIR / "model.joblib",
            metrics_path=CHAMPION_DIR / "metrics.json",
            scoring_path=DATA_DIR / "incoming_scoring.csv",
        )

    @task
    def run_batch_inference(preflight: Dict[str, Any]) -> Dict[str, Any]:
        """Load active champion model and score every row in incoming_scoring.csv."""
        ctx = get_current_context()
        safe_run_id = ctx["run_id"].replace(":", "_").replace("+", "_")
        return run_batch_scoring(
            model_path=preflight["model_path"],
            scoring_path=preflight["scoring_path"],
            output_scored_path=TMP_DIR / f"scored_{safe_run_id}.csv",
        )

    @task
    def save_batch_predictions(inference_info: Dict[str, Any]) -> str:
        """Write timestamped batch predictions to artifacts/predictions/batch_<run_id>.csv."""
        ctx = get_current_context()
        safe_run_id = ctx["run_id"].replace(":", "_").replace("+", "_")
        dest = PREDICTIONS_DIR / f"batch_{safe_run_id}.csv"
        saved_path = save_batch_predictions_file(
            scored_path=inference_info["scored_path"],
            dest_path=dest,
        )
        print(f"Saved batch predictions -> {saved_path}")
        return saved_path

    @task
    def compute_monitoring_stats(inference_info: Dict[str, Any]) -> Dict[str, Any]:
        """Compute monitoring summary and save to artifacts/batch_stats.json."""
        stats = compute_monitoring_summary(
            scored_path=inference_info["scored_path"],
            metrics_path=CHAMPION_DIR / "metrics.json",
            stats_path=ARTIFACTS_DIR / "batch_stats.json",
        )
        print(f"Computed monitoring stats: {stats}")
        return stats

    preflight = check_inputs_and_model()
    inference_info = run_batch_inference(preflight)
    save_batch_predictions(inference_info)
    compute_monitoring_stats(inference_info)


batch_scoring_pipeline()
