FROM python:3.12.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

WORKDIR /app
COPY requirements-api.txt .
COPY airflow/requirements.txt airflow/requirements.txt
RUN pip install --no-cache-dir -r requirements-api.txt
COPY app ./app
COPY include/ml ./include/ml
COPY aws/sagemaker_train.py ./aws/sagemaker_train.py

EXPOSE 8080
ENTRYPOINT ["python", "-m", "aws.sagemaker_train"]
