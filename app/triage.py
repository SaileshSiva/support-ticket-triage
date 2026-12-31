"""Triage one ticket: predict its category, then draft a summary and reply for the agent."""
import json
import logging
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.drafting import InvalidDraft, validate_draft, write_draft
from app.masking import mask

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
MAX_LENGTH = 5000
SERVICE_ERRORS = (BotoCoreError, ClientError)
# Short limits, so an outage hands the ticket to a person instead of leaving it waiting.
NETWORK = Config(connect_timeout=5, read_timeout=30, retries={"mode": "standard", "total_max_attempts": 2})


class Blocked(Exception):
    pass


def load_settings():
    names = ("aws.json", "app.json", "gate.json")
    return {key: value for name in names for key, value in json.loads((ROOT / "config" / name).read_text()).items()}


def describe(error):
    """Name the error for the log without including any ticket text."""
    if isinstance(error, ClientError):
        return error.response["Error"]["Code"]
    return type(error).__name__


def make_clients(region):
    session = boto3.Session(region_name=region)
    return session.client("sagemaker-runtime", config=NETWORK), session.client("bedrock-runtime", config=NETWORK)


def predict_category(runtime, endpoint, text, categories):
    response = runtime.invoke_endpoint(
        EndpointName=endpoint, ContentType="application/json", Body=json.dumps({"text": text})
    )
    prediction = json.loads(response["Body"].read())
    category, confidence = prediction["category"], prediction["confidence"]
    if category not in categories or not 0 <= confidence <= 1:
        raise ValueError("unexpected prediction")
    return category, confidence


def check_with_guardrail(bedrock, settings, source, text):
    """Return the text, with any personal details masked, or raise Blocked."""
    response = bedrock.apply_guardrail(
        guardrailIdentifier=settings["guardrail_id"],
        guardrailVersion=settings["guardrail_version"],
        source=source,
        content=[{"text": {"text": text}}],
    )
    if response["action"] == "NONE":
        return text
    actions = {
        finding["action"]
        for assessment in response["assessments"]
        for name, policy in assessment.items() if name.endswith("Policy")
        for findings in policy.values()
        for finding in findings
    }
    # Anything other than masking counts as blocked, including actions this code does not know.
    if actions != {"ANONYMIZED"}:
        raise Blocked
    return response["outputs"][0]["text"]


def triage(text, runtime, bedrock, settings, write_draft=write_draft):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_LENGTH:
        raise ValueError(f"The ticket must have between 1 and {MAX_LENGTH} characters")

    result = {"category": None, "confidence": None, "summary": None, "reply": None, "needs_person": []}

    try:
        category, confidence = predict_category(runtime, settings["endpoint_name"], text, settings["categories"])
        result["confidence"] = confidence
        if confidence >= settings["min_confidence"]:
            result["category"] = category
        else:
            result["needs_person"].append("Choose the category: the model is not sure")
    except (*SERVICE_ERRORS, ValueError, KeyError, TypeError) as error:
        log.warning("Category service failed: %s", describe(error))
        result["needs_person"].append("Choose the category: the category service is not available")

    try:
        safe_text = check_with_guardrail(bedrock, settings, "INPUT", mask(text))
        draft = validate_draft(write_draft(bedrock, settings["text_model"], safe_text, result["category"]))
        output = f"{draft['summary']}\n{draft['reply']}"
        if check_with_guardrail(bedrock, settings, "OUTPUT", output) != output:
            raise InvalidDraft("the draft contains personal details")
        result.update(draft)
    except Blocked:
        result["needs_person"].append("Write the reply: the safety filter blocked this ticket or its draft")
    except InvalidDraft as error:
        result["needs_person"].append(f"Write the reply: {error}")
    except (*SERVICE_ERRORS, KeyError, IndexError, TypeError) as error:
        log.warning("Drafting service failed: %s", describe(error))
        result["needs_person"].append("Write the reply: the drafting service is not available")
    return result
