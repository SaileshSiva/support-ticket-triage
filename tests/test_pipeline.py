import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sagemaker.workflow.pipeline_context import PipelineSession

from pipeline.run_pipeline import build_pipeline


@pytest.fixture(scope="module")
def steps():
    # Fake credentials: this test must never reach a real account.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AWS_ACCESS_KEY_ID", "test")
        patch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        yield build_steps()


def build_steps():
    config = json.loads(Path("config/aws.json").read_text())
    session = PipelineSession(boto_session=MagicMock(region_name=config["region"]), default_bucket=config["bucket"])
    pipeline = build_pipeline(config, "arn:aws:iam::000000000000:role/test", session, "test")
    return {step["Name"]: step for step in json.loads(pipeline.definition())["Steps"]}


def register_step(steps):
    return next(step for name, step in steps.items() if name.startswith("RegisterModel"))


def test_model_is_registered_only_after_the_gate(steps):
    assert "QualityGate" in register_step(steps)["DependsOn"]


def test_registered_model_waits_for_approval(steps):
    assert register_step(steps)["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"


def test_gate_reads_the_scores_of_the_same_run(steps):
    sources = [str(i["S3Input"]["S3Uri"]) for i in steps["QualityGate"]["Arguments"]["ProcessingInputs"]]
    assert any("EvaluateModel" in source for source in sources)
