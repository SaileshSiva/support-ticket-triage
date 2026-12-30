"""Create or update the SageMaker pipeline and run it."""
import argparse
import json
import subprocess
from pathlib import Path

import boto3
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.functions import Join
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

ROOT = Path(__file__).resolve().parents[1]
SKLEARN_VERSION = "1.4-2"
WORK = "/opt/ml/processing"


def build_pipeline(config, role, session, commit):
    labels = ParameterString("Labels", default_value="correct", enum_values=["correct", "shuffled"])

    def processor(name):
        return SKLearnProcessor(
            framework_version=SKLEARN_VERSION,
            role=role,
            instance_type="ml.t3.large",
            instance_count=1,
            max_runtime_in_seconds=900,
            base_job_name=name,
            sagemaker_session=session,
        )

    prepare = ProcessingStep(
        name="PrepareData",
        step_args=processor("prepare").run(
            code=str(ROOT / "src/prepare.py"),
            inputs=[ProcessingInput(source=str(ROOT / "data/tickets.csv"), destination=f"{WORK}/input")],
            outputs=[ProcessingOutput(output_name="data", source=f"{WORK}/output")],
            arguments=["--input", f"{WORK}/input/tickets.csv", "--output-dir", f"{WORK}/output"],
        ),
    )
    data = prepare.properties.ProcessingOutputConfig.Outputs["data"].S3Output.S3Uri

    estimator = SKLearn(
        entry_point="train.py",
        source_dir=str(ROOT / "src"),
        framework_version=SKLEARN_VERSION,
        role=role,
        instance_type="ml.m5.large",
        instance_count=1,
        max_run=900,
        hyperparameters={"labels": labels},
        sagemaker_session=session,
    )
    train = TrainingStep(name="TrainModel", step_args=estimator.fit({"train": TrainingInput(data)}))
    model_data = train.properties.ModelArtifacts.S3ModelArtifacts

    evaluate = ProcessingStep(
        name="EvaluateModel",
        step_args=processor("evaluate").run(
            code=str(ROOT / "src/evaluate.py"),
            inputs=[
                ProcessingInput(source=model_data, destination=f"{WORK}/model"),
                ProcessingInput(source=data, destination=f"{WORK}/data"),
            ],
            outputs=[ProcessingOutput(output_name="evaluation", source=f"{WORK}/evaluation")],
            arguments=[
                "--test", f"{WORK}/data/test.csv",
                "--model-dir", f"{WORK}/model",
                "--output-dir", f"{WORK}/evaluation",
            ],
        ),
    )
    evaluation = evaluate.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri

    gate = ProcessingStep(
        name="QualityGate",
        step_args=processor("gate").run(
            code=str(ROOT / "src/gate.py"),
            inputs=[
                ProcessingInput(source=evaluation, destination=f"{WORK}/evaluation"),
                ProcessingInput(source=str(ROOT / "config/gate.json"), destination=f"{WORK}/config"),
            ],
            arguments=[
                "--metrics", f"{WORK}/evaluation/metrics.json",
                "--minimums", f"{WORK}/config/gate.json",
            ],
        ),
    )

    model = Model(
        image_uri=estimator.training_image_uri(),
        model_data=model_data,
        role=role,
        env={"SAGEMAKER_PROGRAM": "inference.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code"},
        sagemaker_session=session,
    )
    metrics = MetricsSource(
        s3_uri=Join(on="/", values=[evaluation, "metrics.json"]), content_type="application/json"
    )
    register = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            model_package_group_name=config["model_group"],
            approval_status="PendingManualApproval",
            model_metrics=ModelMetrics(model_statistics=metrics),
            customer_metadata_properties={"commit": commit},
        ),
        # The gate stops with an error when a model fails, so this step never runs for a bad model.
        depends_on=[gate],
    )

    return Pipeline(
        name=config["pipeline_name"],
        parameters=[labels],
        steps=[prepare, train, evaluate, gate, register],
        sagemaker_session=session,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", choices=["correct", "shuffled"], default="correct")
    args = parser.parse_args()

    config = json.loads((ROOT / "config/aws.json").read_text())
    boto_session = boto3.Session(region_name=config["region"])
    role = boto_session.client("iam").get_role(RoleName=config["role_name"])["Role"]["Arn"]
    commit = subprocess.check_output(["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True).strip()
    session = PipelineSession(boto_session=boto_session, default_bucket=config["bucket"])

    pipeline = build_pipeline(config, role, session, commit)
    pipeline.upsert(role_arn=role)
    execution = pipeline.start(parameters={"Labels": args.labels})
    print("Started run", execution.arn.split("/")[-1])
