# Technical decision note: support ticket triage

**Purpose.** The system sorts support tickets and drafts replies. A custom model predicts the category, and a foundation model writes a summary and reply. A support agent checks both, so a mistake should cause delay rather than direct harm to a customer.

## Architecture and implementation

- **Classifier:** character TF-IDF with logistic regression. It is cheap, fast to train and enough for short tickets.
- **Pipeline:** SageMaker Pipelines prepares data, trains, evaluates, applies the gate and registers the model. Tickets built from the same sentence stay on one side of the train and test split.
- **Deployment:** a separate GitHub Actions workflow, started by hand with a version number. It signs in to AWS with short-lived credentials limited to the main branch, so no AWS keys are stored.
- **Serving:** a serverless SageMaker endpoint, which has no compute cost when idle. Only requests signed with AWS credentials are accepted.

## Registration and release criteria

- **Gate:** macro F1 of at least 0.85, and recall of at least 0.80 in every category. The second rule stops a good average from hiding a weak category. If either fails, the pipeline stops before registration.
- **Result:** version 1 scored 0.919, with a lowest recall of 0.894. A model trained on shuffled labels scored 0.178 and was rejected, both locally and on AWS. Real accuracy would probably be lower: the data is synthetic, the test tickets are new wordings of known problems, and the test set was seen while fixing faults in the data.
- **Release:** a person must approve the version. The deployment script refuses any version that is not approved.

## Foundation model safety controls

1. Before text goes to Bedrock, code masks emails, phone and card numbers, common name patterns, and passwords and PINs that contain digits. The classifier, in the same AWS account, receives the original text. A Bedrock guardrail masks other names it detects and blocks prompt attacks before Nova Lite sees the ticket.
2. Code rejects a draft that is empty, too long, or contains personal details, links, placeholders or common false promises such as "we have refunded you".
3. The guardrail checks the draft and blocks insults, other harmful content and professional advice. Insults are allowed in tickets, because angry customers still need help.

## Failure handling

- The category and the draft fail separately. If Bedrock is down, the agent still gets the category. If the endpoint is down, the agent still gets the draft.
- Calls have time limits and one retry. A blocked, invalid or unchecked draft is never shown.
- If confidence is below 0.4, the agent chooses the category. In cross-validation on the training tickets, this caught 95% of mistakes and sent 35% of tickets to a person.

## Rollback

Example: version 2 is live and must be replaced by version 1.

1. **Perform:** check that version 1 is still approved, then run the **Deploy model** workflow with version 1. SageMaker keeps version 2 running until version 1 is ready.
2. **Verify:** the workflow must show `LIVE: version 1`. Its access check sends a signed request and fails unless `version-1` answers. The predicted category for the test ticket should be Billing.
3. **Follow up:** reject version 2 in the registry so that it cannot be deployed again.

This uses the same workflow that deployed version 1. A live rollback was not tested, because only one version has been registered.
