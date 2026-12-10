# PropVal Analytics

PropVal estimates median home values for California census block groups. Airflow trains and promotes a champion, runs scheduled batch scoring, and publishes monitoring data. FastAPI serves the champion, and Streamlit provides an HTTP client for manual testing. Predictions are in units of $100,000.

## Local setup

Use Python 3.12, Docker Desktop with the WSL 2 backend on Windows or Docker Engine on Linux, and the Astro CLI. Run commands from the repository root. The examples below use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m include.ml.load_data --output-dir data --seed 42
python -m include.ml.train --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib --seed 42
python -m include.ml.evaluate --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge --seed 42
```

Run the baseline steps on a fresh checkout. Repeating the training and evaluation commands writes over the active champion. On Linux, activate the virtual environment with `source .venv/bin/activate`.

## Airflow orchestration

Use the pinned Astro Runtime image for the two DAGs. The root Dockerfile packages the inference service. Astro receives a separate Airflow image and mounts `data/` and `artifacts/` on the host through `docker-compose.override.yml`.

```powershell
docker build -t propval-airflow:3.4-1 airflow
astro dev start --image-name propval-airflow:3.4-1 --env .env.example --no-proxy --no-browser --wait 5m
astro dev run dags list-import-errors
astro dev run dags list
astro dev run dags unpause retrain_and_promote_pipeline
astro dev run dags trigger retrain_and_promote_pipeline
```

Open [Airflow](http://localhost:8080) and wait for the retraining run to finish. Candidate scores are available in the XComs of both training tasks and in `log_pipeline_summary`. Then start batch scoring.

```powershell
astro dev run dags unpause batch_scoring_pipeline
astro dev run dags trigger batch_scoring_pipeline
Get-Content artifacts/batch_stats.json
```

The retraining DAG runs daily. The independent batch DAG runs every six hours. Follow the [failure and recovery walkthrough](docs/airflow_demo.md) to exercise the batch preflight retries. Use `astro dev stop` to stop Airflow.

## FastAPI and Streamlit

The services have defaults for the paths in `.env.example`. Set any overrides in the shell before starting the relevant service. Container launches can pass a file via Docker's `--env-file`.

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In a second terminal with the virtual environment active, start Streamlit.

```powershell
python -m streamlit run frontend/app.py --server.port 8501
```

Open [Swagger](http://127.0.0.1:8000/docs) and the [Streamlit frontend](http://127.0.0.1:8501). Run the endpoint client in a third terminal.

```powershell
python client/test_client.py --base-url http://127.0.0.1:8000
```

In Streamlit, submit the prefilled property, set MedInc to zero and submit again to see HTTP 422, then open the stats card and reload the champion. The response includes the old and new versions. To demonstrate switching versions, start the API against Champion 1.0.0, run the retraining DAG, then reload after promotion to 2.0.0.

## Backend container

Build after the champion artifacts exist. The Docker image includes the champion files and runs the API as a non-root user. Stop the host API first if publishing to port 8000, or use `8001:8000` to run both.

```powershell
docker build -t propval-api:local .
docker run --rm --name propval-api -p 127.0.0.1:8000:8000 propval-api:local
python client/test_client.py --base-url http://127.0.0.1:8000
```

For live Airflow updates, mount the artifact directory and restart the container once with the mount. The API then reads batch stats from the mount per request and reloads the champion there on demand.

```powershell
$modelArtifacts = (Resolve-Path artifacts).Path
docker run --rm --name propval-api -p 127.0.0.1:8000:8000 --mount "type=bind,source=$modelArtifacts,target=/app/artifacts" propval-api:local
```

## AWS deployment

The [AWS walkthrough](docs/aws.md) covers managed training, SageMaker Serverless Inference, the FastAPI container on EC2, and the Lambda Function URL proxy. Confirm eligibility and applicable charges for your own AWS account and region before provisioning.
