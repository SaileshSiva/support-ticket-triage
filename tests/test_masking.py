import csv
import re

import pytest

from app.masking import mask
from data.generate_tickets import FIRST_NAMES, LAST_NAMES


@pytest.mark.parametrize("text, expected", [
    ("Write to a.b+c@example.co.uk today", "Write to [EMAIL] today"),
    ("Card 4111 1111 1111 1111 was charged", "Card [CARD] was charged"),
    ("Card 4111-1111-1111-1111.", "Card [CARD]."),
    ("Call +1 202 555 0184 or 077 123 4567.", "Call [PHONE] or [PHONE]."),
    ("My name is Ayesha Rajan. Please help.", "My name is [NAME]. Please help."),
    ("Meera Perera, meera@example.com, +1 202 555 0183", "[NAME], [EMAIL], [PHONE]"),
    ("My password is Blue42!", "My password is [SECRET]"),
    ("password is: Blue42", "password is: [SECRET]"),
    ("PIN 1234 and password = Blue42", "PIN [SECRET] and password = [SECRET]"),
])
def test_personal_details_are_masked(text, expected):
    assert mask(text) == expected


@pytest.mark.parametrize("text", [
    "Order 5930 cost $217.06 on 2026-12-31.",
    "Order 5930 2026-12-31 10:30 was late.",
    "My password is not working. I reset my password 3 times.",
])
def test_useful_details_are_kept(text):
    assert mask(text) == text


def test_no_personal_details_remain_in_any_synthetic_ticket():
    with open("data/tickets.csv") as file:
        masked = [mask(row["text"]) for row in csv.DictReader(file)]
    details = re.compile("|".join(["@", "555", *FIRST_NAMES, *LAST_NAMES]))
    assert [text for text in masked if details.search(text)] == []
