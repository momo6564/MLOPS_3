"""Manage the assignment's SageMaker training job and serverless endpoint."""

import argparse
import json

import boto3

from client.test_client import SAMPLE


def train(sagemaker, args):
    inputs = [
        {
            "ChannelName": name,
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"{args.input_prefix.rstrip('/')}/{name}/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }
        for name in ("training", "evaluation")
    ]
    sagemaker.create_training_job(
        TrainingJobName=args.name,
        RoleArn=args.role,
        AlgorithmSpecification={"TrainingImage": args.image, "TrainingInputMode": "File"},
        HyperParameters={"model_name": args.model_name, "model_version": args.model_version},
        InputDataConfig=inputs,
        OutputDataConfig={"S3OutputPath": args.output_prefix},
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": 600},
    )
    sagemaker.get_waiter("training_job_completed_or_stopped").wait(TrainingJobName=args.name)
    job = sagemaker.describe_training_job(TrainingJobName=args.name)
    if job["TrainingJobStatus"] != "Completed":
        raise SystemExit(f"Training status {job['TrainingJobStatus']}: {job.get('FailureReason', '')}")
    print(json.dumps({
        "training_job": args.name,
        "status": job["TrainingJobStatus"],
        "model_tarball": job["ModelArtifacts"]["S3ModelArtifacts"],
    }, indent=2))


def deploy(sagemaker, args):
    job = sagemaker.describe_training_job(TrainingJobName=args.job)
    sagemaker.create_model(
        ModelName=args.name,
        ExecutionRoleArn=args.role,
        PrimaryContainer={
            "Image": job["AlgorithmSpecification"]["TrainingImage"],
            "ModelDataUrl": job["ModelArtifacts"]["S3ModelArtifacts"],
        },
    )
    sagemaker.create_endpoint_config(
        EndpointConfigName=args.name,
        ProductionVariants=[{
            "VariantName": "PropVal",
            "ModelName": args.name,
            "ServerlessConfig": {"MemorySizeInMB": args.memory, "MaxConcurrency": 2},
        }],
    )
    sagemaker.create_endpoint(EndpointName=args.name, EndpointConfigName=args.name)
    sagemaker.get_waiter("endpoint_in_service").wait(EndpointName=args.name)
    print(json.dumps({"endpoint": args.name, "status": "InService"}, indent=2))


def invoke(runtime, name):
    response = runtime.invoke_endpoint(
        EndpointName=name, Body=json.dumps(SAMPLE),
        ContentType="application/json", Accept="application/json",
    )
    with response["Body"] as body:
        print(json.dumps(json.load(body), indent=2))


def delete(sagemaker, name):
    sagemaker.delete_endpoint(EndpointName=name)
    sagemaker.get_waiter("endpoint_deleted").wait(EndpointName=name)
    sagemaker.delete_endpoint_config(EndpointConfigName=name)
    sagemaker.delete_model(ModelName=name)
    print(json.dumps({"endpoint": name, "status": "Deleted"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "deploy", "invoke", "delete"):
        sub = commands.add_parser(command)
        sub.add_argument("--name", required=True)
        if command in {"train", "deploy"}:
            sub.add_argument("--role", required=True)
        if command == "train":
            sub.add_argument("--image", required=True)
            sub.add_argument("--input-prefix", required=True)
            sub.add_argument("--output-prefix", required=True)
            sub.add_argument("--instance-type", required=True)
            sub.add_argument("--model-name", choices=["hist_gb", "random_forest"], default="hist_gb")
            sub.add_argument("--model-version", default="2.0.0")
        if command == "deploy":
            sub.add_argument("--job", required=True)
            sub.add_argument("--memory", choices=[1024, 2048], type=int, default=2048)
    args = parser.parse_args()
    if args.command == "invoke":
        invoke(boto3.client("sagemaker-runtime", region_name=args.region), args.name)
        return
    sagemaker = boto3.client("sagemaker", region_name=args.region)
    if args.command == "delete":
        delete(sagemaker, args.name)
    elif args.command == "train":
        train(sagemaker, args)
    else:
        deploy(sagemaker, args)


if __name__ == "__main__":
    main()
