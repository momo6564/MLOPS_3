# Milestone 1: Airflow DAGs & Failure/Retry Recovery Demo

Start the Airflow stack and generate champion artifacts using the [setup instructions](../README.md). Verify each manual run in the Airflow UI by its run ID.

## 1. Verify Zero DAG Import Errors
```powershell
astro dev run dags list-import-errors
astro dev run dags list
```

## 2. Trigger DAG 1 (`retrain_and_promote_pipeline`)
```powershell
astro dev run dags unpause retrain_and_promote_pipeline
astro dev run dags trigger retrain_and_promote_pipeline
```

## 3. Trigger DAG 2 (`batch_scoring_pipeline`)
```powershell
astro dev run dags unpause batch_scoring_pipeline
astro dev run dags trigger batch_scoring_pipeline
```

## 4. Controlled Failure, Retry, and Recovery Demo on DAG 2
1. Temporarily move `data/incoming_scoring.csv` so `check_inputs_and_model` fails:
   ```powershell
   Rename-Item data/incoming_scoring.csv incoming_scoring.csv.bak
   ```
2. Trigger `batch_scoring_pipeline` and let Airflow execute `retries=2` (`retry_delay=20s`):
   ```powershell
   astro dev run dags trigger batch_scoring_pipeline
   ```
   Wait ~60 seconds for all 3 attempts (`attempt=1`, `attempt=2`, `attempt=3`) to log `FileNotFoundError: Incoming scoring CSV missing` and mark the run `failed`.
3. Restore `data/incoming_scoring.csv`:
   ```powershell
   Rename-Item data/incoming_scoring.csv.bak incoming_scoring.csv
   ```
4. Trigger a clean recovery run:
   ```powershell
   astro dev run dags trigger batch_scoring_pipeline
   ```
   Verify the new run completes with state `success` and updates `artifacts/batch_stats.json` and `artifacts/predictions/batch_<run_id>.csv`.
