"""Check that the endpoint answers signed requests, refuses unsigned ones and runs the expected version."""
import argparse
import json
import sys
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
TICKET = "I was charged twice, please refund my card."


def invoke(client, endpoint):
    return client.invoke_endpoint(
        EndpointName=endpoint, ContentType="application/json", Body=json.dumps({"text": TICKET})
    )


def check_signed(client, endpoint, version):
    response = invoke(client, endpoint)
    variant = response["InvokedProductionVariant"]
    print("Signed request: accepted")
    print("  Ticket:", TICKET)
    print("  Prediction:", response["Body"].read().decode())
    print("  Answered by:", variant)
    if variant != f"version-{version}":
        sys.exit(f"FAILED: expected version-{version}")


def check_unsigned(client, endpoint):
    try:
        invoke(client, endpoint)
    except ClientError as error:
        status = error.response["ResponseMetadata"]["HTTPStatusCode"]
        if status != 403:
            raise
        print(f"Unsigned request: refused (HTTP {status}, {error.response['Error']['Code']})")
    else:
        sys.exit("FAILED: the endpoint answered a request without sign-in")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()

    config = json.loads((ROOT / "config/aws.json").read_text())
    session = boto3.Session(region_name=config["region"])
    check_signed(session.client("sagemaker-runtime"), config["endpoint_name"], args.version)
    unsigned = session.client("sagemaker-runtime", config=Config(signature_version=UNSIGNED))
    check_unsigned(unsigned, config["endpoint_name"])
