import io
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError, WaiterError

from deployment.check_access import check_signed, check_unsigned
from deployment.deploy import deploy

CONFIG = {"model_group": "tickets", "endpoint_name": "tickets"}


def sagemaker_client(status="Approved", endpoints=(), endpoint_status="InService", update_works=True):
    client = MagicMock()
    client.get_paginator.return_value.paginate.return_value = [{"ModelPackageSummaryList": [
        {"ModelPackageVersion": 1, "ModelApprovalStatus": status, "ModelPackageArn": "package-1"}
    ]}]
    client.list_endpoints.return_value = {"Endpoints": [
        {"EndpointName": name, "EndpointStatus": endpoint_status} for name in endpoints
    ]}

    def describe_endpoint(EndpointName):
        new = client.create_endpoint_config.call_args.kwargs["EndpointConfigName"]
        if update_works:
            return {"EndpointConfigName": new}
        return {"EndpointConfigName": "previous", "FailureReason": "model process exited"}

    client.describe_endpoint.side_effect = describe_endpoint
    return client


@pytest.mark.parametrize("status, version", [("PendingManualApproval", 1), ("Rejected", 1), ("Approved", 2)])
def test_unapproved_or_unknown_version_is_refused(status, version):
    client = sagemaker_client(status)
    with pytest.raises(SystemExit, match="REFUSED"):
        deploy(client, CONFIG, "role", version)
    client.create_model.assert_not_called()


def test_first_deployment_creates_the_endpoint():
    client = sagemaker_client(endpoints=["tickets-other"])
    deploy(client, CONFIG, "role", 1)
    model = client.create_model.call_args.kwargs
    variant = client.create_endpoint_config.call_args.kwargs["ProductionVariants"][0]
    assert model["PrimaryContainer"]["ModelPackageName"] == "package-1"
    assert model["PrimaryContainer"]["Environment"] == {
        "PYTHONPATH": "/opt/ml/model/code",
        "SAGEMAKER_PROGRAM": "inference.py",
        "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
    }
    assert variant["ModelName"] == model["ModelName"]
    assert variant["VariantName"] == "version-1"
    client.create_endpoint.assert_called_once()
    client.update_endpoint.assert_not_called()


def test_later_deployment_updates_the_endpoint():
    client = sagemaker_client(endpoints=["tickets"])
    deploy(client, CONFIG, "role", 1)
    client.update_endpoint.assert_called_once()
    client.create_endpoint.assert_not_called()


def test_failed_endpoint_must_be_deleted_first():
    client = sagemaker_client(endpoints=["tickets"], endpoint_status="Failed")
    with pytest.raises(SystemExit, match="Delete it"):
        deploy(client, CONFIG, "role", 1)
    client.create_model.assert_not_called()


def test_startup_failure_shows_the_reason():
    client = sagemaker_client()
    client.get_waiter.return_value.wait.side_effect = WaiterError("EndpointInService", "failed", {})
    client.describe_endpoint.side_effect = None
    client.describe_endpoint.return_value = {"EndpointStatus": "Failed", "FailureReason": "model process exited"}
    with pytest.raises(SystemExit, match="model process exited"):
        deploy(client, CONFIG, "role", 1)


def test_failed_update_is_reported():
    with pytest.raises(SystemExit, match="previous model is still live: model process exited"):
        deploy(sagemaker_client(endpoints=["tickets"], update_works=False), CONFIG, "role", 1)


def test_wrong_live_version_is_reported():
    client = MagicMock()
    client.invoke_endpoint.return_value = {"InvokedProductionVariant": "version-1", "Body": io.BytesIO(b"{}")}
    check_signed(client, "tickets", 1)
    with pytest.raises(SystemExit, match="expected version-2"):
        check_signed(client, "tickets", 2)


def refusal(status):
    error = {"Error": {"Code": "Test"}, "ResponseMetadata": {"HTTPStatusCode": status}}
    return ClientError(error, "InvokeEndpoint")


def test_unsigned_request_must_be_refused():
    client = MagicMock()
    with pytest.raises(SystemExit, match="without sign-in"):
        check_unsigned(client, "tickets")
    client.invoke_endpoint.side_effect = refusal(403)
    check_unsigned(client, "tickets")
    client.invoke_endpoint.side_effect = refusal(500)
    with pytest.raises(ClientError):
        check_unsigned(client, "tickets")
