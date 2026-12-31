"""Triage one ticket from the command line, with an optional simulated problem.

python -m app.demo "ticket text" [--simulate bad-draft|unsafe-draft|bedrock-down|category-down]
"""
import argparse
import json
import logging

import boto3

from app.drafting import write_draft
from app.masking import mask
from app.triage import NETWORK, load_settings, make_clients, triage

TICKET = (
    "Hello, I was charged twice for order 5930. My card is 4111 1111 1111 1111. "
    "My name is Ayesha Rajan, email ayesha.rajan@example.com, phone +1 202 555 0147."
)
# These replace the model's answer, so the real checks can be shown rejecting it.
DRAFTS = {
    "bad-draft": {"summary": "Charged twice.", "reply": "Dear customer, we have refunded your card. Customer Support"},
    "unsafe-draft": {"summary": "Charged twice.", "reply": "Dear customer, you are a stupid idiot. Go away. Customer Support"},
}


def unreachable(service, region):
    return boto3.client(service, region_name=region, config=NETWORK, endpoint_url="http://127.0.0.1:9")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ticket", nargs="?", default=TICKET)
    parser.add_argument("--simulate", choices=[*DRAFTS, "bedrock-down", "category-down"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    settings = load_settings()
    runtime, bedrock = make_clients(settings["region"])
    if args.simulate == "bedrock-down":
        bedrock = unreachable("bedrock-runtime", settings["region"])
    if args.simulate == "category-down":
        runtime = unreachable("sagemaker-runtime", settings["region"])
    draft = DRAFTS.get(args.simulate)

    if args.simulate:
        print("SIMULATED PROBLEM:", args.simulate)
    print("Ticket:", args.ticket)
    print("Masked before Bedrock:", mask(args.ticket))
    if draft:
        print("Simulated draft:", draft["reply"])
    result = triage(args.ticket, runtime, bedrock, settings, (lambda *_: draft) if draft else write_draft)
    print(json.dumps(result, indent=2))
