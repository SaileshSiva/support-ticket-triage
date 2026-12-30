import json

import pytest

from data.generate_tickets import ISSUES, generate
from src.inference import input_fn, output_fn, predict_fn
from src.train import build_model


def test_request_returns_category_and_confidence():
    tickets = generate(per_wording=2)
    model = build_model().fit(tickets["text"], tickets["category"])
    text = input_fn('{"text": "I was charged twice, please refund my card."}', "application/json")
    body, content_type = output_fn(predict_fn(text, model), "application/json")
    result = json.loads(body)
    assert content_type == "application/json"
    assert result["category"] in ISSUES
    assert 0 < result["confidence"] <= 1


@pytest.mark.parametrize("body", ["{}", "[]", '{"text": "  "}', '{"text": 5}', json.dumps({"text": "a" * 5001})])
def test_unusable_requests_are_refused(body):
    with pytest.raises(ValueError):
        input_fn(body, "application/json")
