import re

from data.generate_tickets import ISSUES, generate
from src.evaluate import evaluate
from src.prepare import split
from src.train import build_model


def test_generation_is_repeatable_and_balanced():
    tickets = generate(per_wording=2)
    assert tickets.equals(generate(per_wording=2))
    assert set(tickets["category"]) == set(ISSUES)
    assert tickets["category"].value_counts().nunique() == 1


def test_only_reserved_contact_details_are_used():
    text = " ".join(generate(per_wording=2)["text"])
    assert set(re.findall(r"@([\w.]*\w)", text)) == {"example.com"}
    assert all(p.startswith("+1 202 555 01") for p in re.findall(r"\+[\d ]+\d", text))


def test_no_sentence_is_repeated():
    sentences = [s for issues in ISSUES.values() for wordings in issues for s in wordings]
    assert len(sentences) == len(set(sentences))


def test_split_keeps_each_wording_on_one_side():
    train, test = split(generate(per_wording=2))
    assert not set(train["wording_id"]) & set(test["wording_id"])
    assert set(test["category"]) == set(ISSUES)


def test_model_learns_better_than_guessing():
    train, test = split(generate(per_wording=2))
    model = build_model().fit(train["text"], train["category"])
    assert evaluate(model, test)["macro_f1"] > 0.5
