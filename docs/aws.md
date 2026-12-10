# AWS deployment

Use a configured AWS CLI profile and verify the Free Tier or credits for EC2, SageMaker training, Serverless Inference, and supporting S3 and ECR usage in your account. Choose a region that supports Serverless Inference. Use the same region for all resources. [AWS Free Tier](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier.html) · [SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html)

## Task 6. SageMaker training and serverless inference

Set the following variables in PowerShell. Use a SageMaker execution role that can read the training CSVs and image and write the resulting model tarball. Use an existing or dedicated S3 bucket in the same region and a SageMaker training instance type that your account covers.

```powershell
$region = '<aws-region>'
$bucket = '<sagemaker-session-bucket>'
$role = '<sagemaker-execution-role-arn>'
$trainingType = '<eligible-sagemaker-training-instance-type>'
$repo = 'propval-sagemaker'
$job = 'propval-train-' + (Get-Date -Format 'yyyyMMddHHmmss')
$endpoint = 'propval-serverless'
$account = aws sts get-caller-identity --query Account --output text
$registry = "$account.dkr.ecr.$region.amazonaws.com"
$image = "$registry/${repo}:3.12.16"
aws ecr create-repository --region $region --repository-name $repo
aws ecr get-login-password --region $region | docker login --username AWS --password-stdin $registry
docker build --platform linux/amd64 -f aws/Dockerfile -t $image .
docker push $image
aws s3 cp data/baseline_train.csv "s3://$bucket/propval/input/training/baseline_train.csv" --region $region
aws s3 cp data/new_batch.csv "s3://$bucket/propval/input/training/new_batch.csv" --region $region
aws s3 cp data/eval_holdout.csv "s3://$bucket/propval/input/evaluation/eval_holdout.csv" --region $region
python -m aws.sagemaker_deploy --region $region train --name $job --role $role --image $image --input-prefix "s3://$bucket/propval/input" --output-prefix "s3://$bucket/propval/output" --instance-type $trainingType
python -m aws.sagemaker_deploy --region $region deploy --name $endpoint --job $job --role $role --memory 2048
python -m aws.sagemaker_deploy --region $region invoke --name $endpoint
```

The default model matches the HistGradientBoosting candidate. To use a different winner, pass the corresponding `--model-name` and `--model-version` to the training command. Capture the inference response and the endpoint's **InService** status.

## Task 7. EC2 and FastAPI

Create an Ubuntu 24.04 LTS x86-64 t3.micro instance when eligible. Attach an instance role with `sagemaker:InvokeEndpoint` on this endpoint. Require IMDSv2 and set its response hop limit to 2 so the container can obtain instance role credentials. Create or select an SSH key pair. Permit TCP 22 from your public IP. Permit TCP 8000 from your client. The Lambda Function URL proxy also needs network connectivity to port 8000.

Build the backend image with the local champion and copy it to the EC2 host. Substitute your instance address and key path.

```powershell
$ec2Ip = '<ec2-public-ip>'
$key = '<local-path-to-key.pem>'
docker build --platform linux/amd64 -t propval-api:local .
docker save propval-api:local -o propval-api.tar
scp -i $key propval-api.tar "ubuntu@${ec2Ip}:propval-api.tar"
ssh -i $key "ubuntu@$ec2Ip"
```

Run these commands on the instance.

```bash
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl enable --now docker
sudo docker load -i propval-api.tar
sudo docker run -d --name propval-api -p 8000:8000 propval-api:local
sudo docker ps
```

From your local terminal, open `http://<EC2_PUBLIC_IP>:8000/docs` and run the client in local inference mode. Capture first and repeated request latencies. Then replace the test container on EC2 to enable SageMaker.

```bash
sudo docker rm -f propval-api
sudo docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker -e AWS_REGION='<aws-region>' \
  -e SAGEMAKER_ENDPOINT_NAME=propval-serverless propval-api:local
sudo docker ps
```

```powershell
python client/test_client.py --base-url "http://${ec2Ip}:8000" --inference-source sagemaker
```

## Task 8. Lambda Function URL and teardown

Create a Lambda function with Python 3.12, handler `lambda_function.lambda_handler`, and an execution role with permission to write CloudWatch logs. Upload a zip with `aws/lambda_function.py` at its root, set a timeout of 75 seconds, and set `EC2_API_URL` to `http://<EC2_PUBLIC_IP>:8000`. In the console create a Function URL with **NONE** authentication for the assignment test, which permits anyone with the URL to call it. Capture the valid prediction, the validation error, and the corresponding CloudWatch execution log.

```powershell
$url = '<lambda-function-url>'
@'
import json
from pathlib import Path
from client.test_client import SAMPLE

Path("artifacts/valid.json").write_text(json.dumps(SAMPLE), encoding="utf-8")
invalid = {name: value for name, value in SAMPLE.items() if name != "MedInc"}
Path("artifacts/invalid.json").write_text(json.dumps(invalid), encoding="utf-8")
'@ | python -
curl.exe -sS -w '\nHTTP %{http_code} total=%{time_total}s\n' -H 'Content-Type: application/json' --data-binary '@artifacts/valid.json' $url
curl.exe -sS -w '\nHTTP %{http_code} total=%{time_total}s\n' -H 'Content-Type: application/json' --data-binary '@artifacts/invalid.json' $url
```

Remove the test resources and capture the AWS console status after each operation. These commands delete the SageMaker endpoint and configuration, delete the Lambda Function URL and function, and terminate the assignment EC2 instance. For partial SageMaker deployments, check whether a model or endpoint configuration exists and remove those resources individually.

```powershell
python -m aws.sagemaker_deploy --region $region delete --name $endpoint
aws lambda delete-function-url-config --region $region --function-name '<lambda-function-name>'
aws lambda delete-function --region $region --function-name '<lambda-function-name>'
aws ec2 terminate-instances --region $region --instance-ids '<assignment-instance-id>'
aws ec2 wait instance-terminated --region $region --instance-ids '<assignment-instance-id>'
```

Remove the assignment-only ECR image, S3 data and output prefixes, leftover EBS volumes or Elastic IPs, and CloudWatch log groups after preserving your evidence. Verify the endpoint and Function URL are gone and the EC2 instance is terminated.
