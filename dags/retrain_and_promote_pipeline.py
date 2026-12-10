"""
DAG 1: Automated Retraining and Champion-Challenger Promotion
============================================================
Merges baseline_train.csv and new_batch.csv, trains Model A (RandomForest)
and Model B (HistGradientBoosting) in parallel, evaluates both on
eval_holdout.csv, and gates promotion to artifacts/champion/ via @task.branch.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

from airflow.sdk import TriggerRule, dag, task

from include.ml.pipeline_helpers import (
    evaluate_champion_vs_challengers,
    merge_and_validate_training_data,
    promote_best_challenger,
    train_and_evaluate_candidate,
)

BASE_DIR = Path("/usr/local/airflow")
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
TMP_DIR = ARTIFACTS_DIR / "tmp"


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Automated retraining and champion-challenger promotion for PropVal.",
    schedule="@daily",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=20),
    },
    tags=["propval", "retraining", "champion-challenger"],
)
def retrain_and_promote_pipeline() -> None:
    @task
    def ingest_and_validate() -> Dict[str, Any]:
        """Merge baseline_train.csv and new_batch.csv, validate schema/nulls/bounds."""
        return merge_and_validate_training_data(
            baseline_path=DATA_DIR / "baseline_train.csv",
            new_batch_path=DATA_DIR / "new_batch.csv",
            output_path=TMP_DIR / "validated_train.csv",
        )

    @task
    def train_model_a_random_forest(ingest_info: Dict[str, Any]) -> Dict[str, Any]:
        """Train and evaluate Model A (RandomForestRegressor, random_state=42)."""
        return train_and_evaluate_candidate(
            data_path=ingest_info["merged_path"],
            eval_path=DATA_DIR / "eval_holdout.csv",
            model_name="random_forest",
            model_family="RandomForestRegressor",
            output_model_path=TMP_DIR / "model_a_rf.joblib",
            random_state=42,
        )

    @task
    def train_model_b_hist_gb(ingest_info: Dict[str, Any]) -> Dict[str, Any]:
        """Train and evaluate Model B (HistGradientBoostingRegressor, random_state=42)."""
        return train_and_evaluate_candidate(
            data_path=ingest_info["merged_path"],
            eval_path=DATA_DIR / "eval_holdout.csv",
            model_name="hist_gb",
            model_family="HistGradientBoostingRegressor",
            output_model_path=TMP_DIR / "model_b_hgb.joblib",
            random_state=42,
        )

    @task.branch
    def evaluate_and_branch(
        model_a_metrics: Dict[str, Any],
        model_b_metrics: Dict[str, Any],
    ) -> str:
        """Route to promote_challenger only if R2 >= 0.78 and delta_R2 >= 0.005."""
        decision = evaluate_champion_vs_challengers(
            candidates=[model_a_metrics, model_b_metrics],
            champion_metrics_path=CHAMPION_DIR / "metrics.json",
            min_r2=0.78,
            min_delta_r2=0.005,
        )
        print(f"Branch decision: {decision['branch']} | {decision['reason']}")
        return decision["branch"]

    @task
    def promote_challenger(
        model_a_metrics: Dict[str, Any],
        model_b_metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Archive current champion and promote winning challenger to artifacts/champion/."""
        decision = evaluate_champion_vs_challengers(
            candidates=[model_a_metrics, model_b_metrics],
            champion_metrics_path=CHAMPION_DIR / "metrics.json",
            min_r2=0.78,
            min_delta_r2=0.005,
        )
        result = promote_best_challenger(
            decision=decision,
            champion_dir=CHAMPION_DIR,
            archive_root=ARCHIVE_DIR,
        )
        print(f"Promotion complete: {result}")
        return result

    @task
    def keep_current_champion(
        model_a_metrics: Dict[str, Any],
        model_b_metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Log comparison and reason for keeping current champion without modifying files."""
        decision = evaluate_champion_vs_challengers(
            candidates=[model_a_metrics, model_b_metrics],
            champion_metrics_path=CHAMPION_DIR / "metrics.json",
            min_r2=0.78,
            min_delta_r2=0.005,
        )
        print(f"Skipping promotion: {decision['reason']}")
        return {
            "action": "kept_champion",
            "reason": decision["reason"],
            "champion_version": decision["champion_version"],
            "champion_r2": decision["champion_r2"],
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(
        ingest_info: Dict[str, Any],
        model_a_metrics: Dict[str, Any],
        model_b_metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Join task summarizing candidate metrics regardless of branch taken."""
        summary = {
            "training_rows": ingest_info["total_rows"],
            "model_a": {
                "family": model_a_metrics["model_family"],
                "rmse": model_a_metrics["rmse"],
                "mae": model_a_metrics["mae"],
                "r2": model_a_metrics["r2"],
            },
            "model_b": {
                "family": model_b_metrics["model_family"],
                "rmse": model_b_metrics["rmse"],
                "mae": model_b_metrics["mae"],
                "r2": model_b_metrics["r2"],
            },
        }
        print(f"Pipeline summary: {summary}")
        return summary

    ingest_info = ingest_and_validate()
    rf_metrics = train_model_a_random_forest(ingest_info)
    hgb_metrics = train_model_b_hist_gb(ingest_info)

    branch_task = evaluate_and_branch(rf_metrics, hgb_metrics)
    promote_task = promote_challenger(rf_metrics, hgb_metrics)
    keep_task = keep_current_champion(rf_metrics, hgb_metrics)
    summary_task = log_pipeline_summary(ingest_info, rf_metrics, hgb_metrics)

    branch_task >> [promote_task, keep_task] >> summary_task


retrain_and_promote_pipeline()
