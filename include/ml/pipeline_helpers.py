"""
PropVal Analytics — Airflow DAG Helper Functions
================================================
Shared orchestration helpers called by Airflow TaskFlow DAGs so DAG files
remain thin and testable.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe
from include.ml.train import train_model


def merge_and_validate_training_data(
    baseline_path: str | Path,
    new_batch_path: str | Path,
    output_path: str | Path,
) -> Dict[str, Any]:
    """Merge baseline_train.csv and new_batch.csv, validate schema/nulls/bounds, and save."""
    df_base = pd.read_csv(baseline_path)
    df_new = pd.read_csv(new_batch_path)
    merged = pd.concat([df_base, df_new], ignore_index=True)

    validate_dataframe(merged, require_target=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)

    return {
        "merged_path": str(out),
        "baseline_rows": int(len(df_base)),
        "new_batch_rows": int(len(df_new)),
        "total_rows": int(len(merged)),
    }


def _extract_hyperparameters(model_path: Path) -> Dict[str, Any]:
    """Extract JSON-serializable hyperparameters from the fitted estimator."""
    pipeline = joblib.load(model_path)
    estimator = pipeline.named_steps["model"]
    params = estimator.get_params()
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


def train_and_evaluate_candidate(
    data_path: str | Path,
    eval_path: str | Path,
    model_name: str,
    model_family: str,
    output_model_path: str | Path,
    candidate_version: str = "2.0.0",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a candidate Pipeline, evaluate on eval_holdout.csv, and return XCom-safe metadata."""
    model_file = train_model(
        data_path=data_path,
        output_path=output_model_path,
        model_name=model_name,
        random_state=random_state,
    )
    metrics = evaluate_model(
        model_path=model_file,
        eval_path=eval_path,
        metrics_path=None,
        model_version=candidate_version,
        model_family=model_family,
        random_state=random_state,
    )
    metrics["model_name"] = model_name
    metrics["model_path"] = str(model_file)
    metrics["hyperparameters"] = _extract_hyperparameters(model_file)
    return metrics


def _bump_major_version(version_str: str) -> str:
    """Increment major semantic version (e.g., 1.0.0 -> 2.0.0)."""
    parts = version_str.strip().split(".")
    try:
        major = int(parts[0]) + 1
    except (ValueError, IndexError):
        major = 2
    return f"{major}.0.0"


def evaluate_champion_vs_challengers(
    candidates: List[Dict[str, Any]],
    champion_metrics_path: str | Path,
    min_r2: float = 0.78,
    min_delta_r2: float = 0.005,
) -> Dict[str, Any]:
    """Compare best challenger against current champion and decide promotion branch."""
    champ_path = Path(champion_metrics_path)
    if not champ_path.exists():
        raise FileNotFoundError(f"Champion metrics not found: {champ_path}")

    champion = json.loads(champ_path.read_text(encoding="utf-8"))
    champ_r2 = float(champion["r2"])
    champ_version = str(champion.get("model_version", "1.0.0"))

    best = max(candidates, key=lambda c: float(c["r2"]))
    best_r2 = float(best["r2"])
    delta_r2 = round(best_r2 - champ_r2, 4)

    promote = (best_r2 >= min_r2) and (delta_r2 >= min_delta_r2)
    if promote:
        reason = (
            f"Promoting {best['model_family']} (R2={best_r2:.4f} >= {min_r2:.2f}, "
            f"delta_R2={delta_r2:+.4f} >= {min_delta_r2:.3f} over v{champ_version} R2={champ_r2:.4f})."
        )
    else:
        reason = (
            f"Keeping Champion v{champ_version} (R2={champ_r2:.4f}); best challenger "
            f"{best['model_family']} had R2={best_r2:.4f}, delta_R2={delta_r2:+.4f}."
        )

    return {
        "branch": "promote_challenger" if promote else "keep_current_champion",
        "promote": promote,
        "reason": reason,
        "champion_version": champ_version,
        "champion_r2": champ_r2,
        "best_candidate": best,
        "delta_r2": delta_r2,
    }


def promote_best_challenger(
    decision: Dict[str, Any],
    champion_dir: str | Path,
    archive_root: str | Path,
) -> Dict[str, Any]:
    """Archive current champion and promote winning challenger to artifacts/champion/."""
    champ_dir = Path(champion_dir)
    champ_model = champ_dir / "model.joblib"
    champ_metrics = champ_dir / "metrics.json"

    old_version = str(decision["champion_version"])
    archive_dir = Path(archive_root) / f"v{old_version}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    if champ_model.exists():
        shutil.copyfile(champ_model, archive_dir / "model.joblib")
    if champ_metrics.exists():
        shutil.copyfile(champ_metrics, archive_dir / "metrics.json")

    best = decision["best_candidate"]
    new_version = _bump_major_version(old_version)

    champ_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best["model_path"], champ_model)

    new_metadata: Dict[str, Any] = {
        "model_version": new_version,
        "model_family": best["model_family"],
        "feature_names": best.get("feature_names", FEATURE_COLUMNS),
        "eval_rows": best["eval_rows"],
        "rmse": best["rmse"],
        "mae": best["mae"],
        "r2": best["r2"],
        "random_state": best.get("random_state", 42),
        "trained_at": best["trained_at"],
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": best.get("hyperparameters", {}),
    }
    champ_metrics.write_text(json.dumps(new_metadata, indent=2), encoding="utf-8")

    return {
        "action": "promoted",
        "archived_to": str(archive_dir),
        "new_version": new_version,
        "model_family": best["model_family"],
        "r2": best["r2"],
    }


def check_batch_inputs(
    model_path: str | Path,
    metrics_path: str | Path,
    scoring_path: str | Path,
) -> Dict[str, Any]:
    """Verify champion artifacts and incoming_scoring.csv exist and pass schema checks."""
    m_path = Path(model_path)
    meta_path = Path(metrics_path)
    s_path = Path(scoring_path)

    if not m_path.exists():
        raise FileNotFoundError(f"Champion model missing: {m_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Champion metrics missing: {meta_path}")
    if not s_path.exists():
        raise FileNotFoundError(f"Incoming scoring CSV missing: {s_path}")

    df = pd.read_csv(s_path)
    validate_dataframe(df, require_target=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return {
        "model_path": str(m_path),
        "metrics_path": str(meta_path),
        "scoring_path": str(s_path),
        "row_count": int(len(df)),
        "model_version": str(meta.get("model_version", "unknown")),
    }


def run_batch_scoring(
    model_path: str | Path,
    scoring_path: str | Path,
    output_scored_path: str | Path,
) -> Dict[str, Any]:
    """Score incoming_scoring.csv with the active champion model and save scored CSV."""
    model = joblib.load(model_path)
    df = pd.read_csv(scoring_path)
    validate_dataframe(df, require_target=False)

    preds = model.predict(df[FEATURE_COLUMNS])
    scored_df = df.copy()
    scored_df["predicted_median_value"] = np.round(preds, 4)

    out = Path(output_scored_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(out, index=False)

    return {
        "scored_path": str(out),
        "record_count": int(len(scored_df)),
    }


def save_batch_predictions_file(
    scored_path: str | Path,
    dest_path: str | Path,
) -> str:
    """Copy scored batch predictions to artifacts/predictions/batch_<run_id>.csv."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(scored_path, dest)
    return str(dest)


def compute_monitoring_summary(
    scored_path: str | Path,
    metrics_path: str | Path,
    stats_path: str | Path,
) -> Dict[str, Any]:
    """Compute batch prediction monitoring stats and save to artifacts/batch_stats.json."""
    df = pd.read_csv(scored_path)
    preds = df["predicted_median_value"]
    meta = json.loads(Path(metrics_path).read_text(encoding="utf-8"))

    stats: Dict[str, Any] = {
        "record_count": int(len(preds)),
        "mean_prediction": round(float(preds.mean()), 4),
        "min_prediction": round(float(preds.min()), 4),
        "max_prediction": round(float(preds.max()), 4),
        "extreme_prediction_count": int(((preds < 0.5) | (preds > 5.0)).sum()),
        "model_version": str(meta.get("model_version", "unknown")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(stats_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
