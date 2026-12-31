"""Replace personal details with placeholders before a ticket leaves the application."""
import re

NAME = r"[A-Z][\w'-]+(?: [A-Z][\w'-]+){0,2}"
DATE = r"\d{4}-\d{2}-\d{2}"
# The order matters: card numbers go before phone numbers, and signatures need the masked email.
RULES = [
    (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]"),
    (rf"(?<!\d)(?!{DATE})\d(?:[ -]?(?!{DATE})\d){{12,18}}(?!\d)", "[CARD]"),
    (rf"(?<!\w)(?!{DATE})\+?\d(?:[ ().-]{{0,2}}(?!{DATE})\d){{8,14}}(?!\d)", "[PHONE]"),
    # Only values with a digit, so "my password is not working" stays readable.
    (r"(?i)\b(password|passcode|pin|cvv)( is:? |: ?| ?= ?| )(?=\S*\d)\S{3,}", r"\1\2[SECRET]"),
    (rf"\b([Mm]y name is|[Mm]y name's) {NAME}", r"\1 [NAME]"),
    (rf"\b{NAME}(?=, \[EMAIL\])", "[NAME]"),
]


def mask(text):
    for pattern, replacement in RULES:
        text = re.sub(pattern, replacement, text)
    return text
