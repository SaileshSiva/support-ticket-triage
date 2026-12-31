import io
import json
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import EndpointConnectionError

from app.drafting import InvalidDraft, validate_draft, write_draft
from app.triage import load_settings, triage

GOOD = {"summary": "The customer was charged twice.", "reply": "Dear customer, the team will check this. Customer Support"}
OUTAGE = EndpointConnectionError(endpoint_url="https://example.com")
ALLOWED = {"action": "NONE", "outputs": [], "assessments": []}


def intervention(action, text=""):
    return {
        "action": "GUARDRAIL_INTERVENED",
        "outputs": [{"text": text}],
        # The same sections as a real answer: only the policies hold findings.
        "assessments": [{
            "contentPolicy": {"filters": [{"action": action}]},
            "sensitiveInformationPolicy": {"piiEntities": [], "regexes": []},
            "invocationMetrics": {"usage": {"contentPolicyUnits": 1}},
            "appliedGuardrailDetails": {"guardrailOrigin": ["REQUEST"], "guardrailOwnership": "SELF"},
        }],
    }


def run(confidence=0.9, category="Billing", draft=GOOD, guardrail=(ALLOWED, ALLOWED), text="I was charged twice"):
    runtime, bedrock = MagicMock(), MagicMock()
    body = json.dumps({"category": category, "confidence": confidence}).encode()
    runtime.invoke_endpoint.return_value = {"Body": io.BytesIO(body)}
    bedrock.apply_guardrail.side_effect = guardrail
    bedrock.converse.return_value = {"output": {"message": {"content": [{"toolUse": {"input": draft}}]}}}
    return triage(text, runtime, bedrock, load_settings()), bedrock


def test_good_ticket_gets_a_category_and_draft():
    result, _ = run()
    assert result == {"category": "Billing", "confidence": 0.9, **GOOD, "needs_person": []}


def test_low_confidence_ticket_goes_to_a_person():
    result, _ = run(confidence=0.39)
    assert result["category"] is None
    assert result["reply"] == GOOD["reply"]
    assert "not sure" in result["needs_person"][0]


def test_unknown_category_is_not_used():
    result, _ = run(category="Refunds")
    assert result["category"] is None
    assert result["needs_person"]


def test_details_masked_in_code_never_reach_bedrock():
    _, bedrock = run(text="My name is Ayesha Rajan, a@example.com, card 4111 1111 1111 1111, +1 202 555 0147")
    sent = str(bedrock.mock_calls)
    for detail in ("Ayesha", "a@example.com", "4111", "0147"):
        assert detail not in sent


def test_model_receives_the_text_masked_by_the_guardrail():
    _, bedrock = run(guardrail=(intervention("ANONYMIZED", "Regards, {NAME}"), ALLOWED), text="Regards, Nimal")
    assert "Regards, {NAME}" in str(bedrock.converse.call_args)
    assert "Nimal" not in str(bedrock.converse.call_args)


def test_blocked_ticket_never_reaches_the_model():
    result, bedrock = run(guardrail=(intervention("BLOCKED"),))
    bedrock.converse.assert_not_called()
    assert result["reply"] is None
    assert "safety filter" in result["needs_person"][0]


@pytest.mark.parametrize("action", ["BLOCKED", "ANONYMIZED", "SOMETHING_NEW"])
def test_unsafe_draft_is_not_shown(action):
    result, _ = run(guardrail=(ALLOWED, intervention(action, "changed")))
    assert result["summary"] is None and result["reply"] is None
    assert result["needs_person"]


@pytest.mark.parametrize("change", [
    {"reply": ""},
    {"reply": 5},
    {"summary": "a" * 301},
    {"extra": "field"},
    {"reply": "Dear customer, write to help@example.com."},
    {"reply": "Dear customer, see https://example.com."},
    {"reply": "Dear [NAME], the team will check."},
    {"reply": "Dear customer, we have refunded your card."},
    {"reply": "Dear customer, your account has been unlocked."},
    {"reply": "Dear customer, we\u2019ve already refunded you."},
    {"reply": "Dear customer, your refund will be processed today."},
    {"reply": "Dear customer, we'll refund you."},
    {"reply": "Dear customer, we are refunding your card."},
    {"reply": "Dear customer, you will receive a full refund."},
    {"summary": "See Example.com/refund."},
])
def test_invalid_draft_is_rejected(change):
    with pytest.raises(InvalidDraft):
        validate_draft({**GOOD, **change})
    result, _ = run(draft={**GOOD, **change})
    assert result["reply"] is None
    assert "Write the reply" in result["needs_person"][0]


def test_answer_without_a_draft_is_rejected():
    bedrock = MagicMock()
    bedrock.converse.return_value = {"output": {"message": {"content": [{"text": "Sure!"}]}}}
    with pytest.raises(InvalidDraft):
        write_draft(bedrock, "model", "ticket", "Billing")


# The second case fails after a good draft exists, so the unchecked draft must be withheld.
@pytest.mark.parametrize("guardrail", [OUTAGE, (ALLOWED, OUTAGE)])
def test_bedrock_outage_keeps_the_category(guardrail):
    result, _ = run(guardrail=guardrail)
    assert result["category"] == "Billing"
    assert result["reply"] is None
    assert "drafting service is not available" in result["needs_person"][0]


@pytest.mark.parametrize("answer", [{"side_effect": OUTAGE}, {"return_value": {}}])
def test_model_outage_or_unreadable_answer_keeps_the_category(answer):
    runtime, bedrock = MagicMock(), MagicMock()
    runtime.invoke_endpoint.return_value = {"Body": io.BytesIO(b'{"category": "Billing", "confidence": 0.9}')}
    bedrock.apply_guardrail.return_value = ALLOWED
    bedrock.converse.configure_mock(**answer)
    result = triage("I was charged twice", runtime, bedrock, load_settings())
    assert result["category"] == "Billing"
    assert result["reply"] is None
    assert "drafting service is not available" in result["needs_person"][0]


def test_category_outage_keeps_the_draft():
    runtime, bedrock = MagicMock(), MagicMock()
    runtime.invoke_endpoint.side_effect = OUTAGE
    bedrock.apply_guardrail.return_value = ALLOWED
    result = triage("Where is my parcel?", runtime, bedrock, load_settings(), lambda *_: GOOD)
    assert result["category"] is None
    assert result["reply"] == GOOD["reply"]
    assert "category service is not available" in result["needs_person"][0]


@pytest.mark.parametrize("text", ["", "  ", None, "a" * 5001])
def test_unusable_ticket_is_refused(text):
    with pytest.raises(ValueError):
        triage(text, MagicMock(), MagicMock(), load_settings())
