"""Put one approved model version live. Deploying an older approved version is the rollback."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import WaiterError

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = "/opt/ml/model/code"


def find_approved_model(client, group, version):
    pages = client.get_paginator("list_model_packages").paginate(ModelPackageGroupName=group)
    for page in pages:
        for package in page["ModelPackageSummaryList"]:
            if package["ModelPackageVersion"] == version:
                status = package["ModelApprovalStatus"]
                if status != "Approved":
                    sys.exit(f"REFUSED: version {version} is {status}, not Approved")
                return package["ModelPackageArn"]
    sys.exit(f"REFUSED: version {version} does not exist in {group}")


def deploy(client, config, role, version):
    package_arn = find_approved_model(client, config["model_group"], version)
    endpoint = config["endpoint_name"]
    existing = client.list_endpoints(NameContains=endpoint)["Endpoints"]
    status = next((item["EndpointStatus"] for item in existing if item["EndpointName"] == endpoint), None)
    if status == "Failed":
        sys.exit(f"FAILED: endpoint {endpoint} cannot be updated. Delete it in SageMaker, then run this again")

    name = f"{endpoint}-v{version}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}"

    client.create_model(
        ModelName=name,
        ExecutionRoleArn=role,
        PrimaryContainer={
            "ModelPackageName": package_arn,
            # The first deployment failed with "No module named 'inference'", so PYTHONPATH adds the code folder.
            # The other two repeat the pipeline's values in case this replaces the registered settings.
            "Environment": {
                "PYTHONPATH": CODE_DIR,
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": CODE_DIR,
            },
        },
    )
    client.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[{
            # SageMaker returns the variant name with each prediction, which shows the version that answered.
            "VariantName": f"version-{version}",
            "ModelName": name,
            "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 2},
        }],
    )

    if status:
        client.update_endpoint(EndpointName=endpoint, EndpointConfigName=name)
    else:
        client.create_endpoint(EndpointName=endpoint, EndpointConfigName=name)

    print(f"Deploying version {version}. This takes a few minutes.")
    try:
        client.get_waiter("endpoint_in_service").wait(
            EndpointName=endpoint, WaiterConfig={"Delay": 30, "MaxAttempts": 60}
        )
    except WaiterError:
        result = client.describe_endpoint(EndpointName=endpoint)
        reason = result.get("FailureReason", "no reason given, it may still be starting")
        sys.exit(f"FAILED: endpoint {endpoint} is {result['EndpointStatus']}: {reason}")

    # After a failed update SageMaker keeps the old model in service, so check which one is live.
    result = client.describe_endpoint(EndpointName=endpoint)
    if result["EndpointConfigName"] != name:
        reason = result.get("FailureReason", "no reason given")
        sys.exit(f"FAILED: version {version} did not start, the previous model is still live: {reason}")
    print(f"LIVE: version {version} on endpoint {endpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()

    config = json.loads((ROOT / "config/aws.json").read_text())
    session = boto3.Session(region_name=config["region"])
    role = session.client("iam").get_role(RoleName=config["role_name"])["Role"]["Arn"]
    deploy(session.client("sagemaker"), config, role, args.version)
