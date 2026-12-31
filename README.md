# Support ticket triage

A small prototype that helps a customer support team sort and answer tickets.

- A **custom model** predicts the ticket category: Billing, Technical issue, Account access, Delivery or General enquiry.
- A **managed foundation model** (Amazon Nova Lite on Amazon Bedrock) writes a short summary and a draft reply.
- A **support agent** checks both before anything is sent. If the model is unsure, or a check or service fails, the agent does that part by hand.

All tickets, names and contact details are synthetic. The design decisions are in the [technical note](TECHNICAL_NOTE.md).

## Architecture

![Architecture diagram](docs/architecture.svg)

## Repository

| Folder | Contents |
|---|---|
| `data/` | Synthetic tickets and the script that generates them |
| `src/` | Data preparation, training, evaluation, quality gate and serving code |
| `pipeline/` | SageMaker pipeline |
| `deployment/` | Deployment script and access check |
| `.github/workflows/` | Deployment workflow |
| `app/` | Masking, drafting, validation and the triage application |
| `config/` | AWS names, gate minimums, guardrail settings and deployment permissions |
| `tests/`, `scripts/` | Automated tests, the local gate test and the confidence limit check |
| `evidence/` | Screenshots and saved results |

## Run it locally

You need Python 3.12. These commands do not use AWS.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
scripts/test_gate.sh good   # passes the quality gate
scripts/test_gate.sh bad    # trained on shuffled labels, so the gate rejects it
```

## Set up AWS

Use the `us-east-1` region and sign in with the AWS CLI. The names are in `config/`. The S3 bucket name and guardrail ID are unique, so replace them with your own.

1. Create a private S3 bucket and put its name in `config/aws.json`. Create a SageMaker execution role named `support-ticket-triage-sagemaker-role`, with the `AmazonSageMakerFullAccess` policy and access to the bucket.
2. Create a SageMaker Studio domain, which is used to view runs and approve models.
3. In Amazon Bedrock, create a guardrail with the settings in `config/guardrail.json`, including the US cross-Region profile. Create a version, then put its ID and version in `config/app.json`.
4. In IAM, add GitHub as an OpenID Connect provider. Create a role that trusts only this repository's `main` branch, with the permissions in `config/github-deploy-policy.json`. Use the exact OIDC subject GitHub gives your repository, which may include numeric IDs.
5. Save the role's ARN as the GitHub Actions secret `AWS_DEPLOY_ROLE_ARN`.

## Run it on AWS

1. **Train and register:** `python pipeline/run_pipeline.py`. Add `--labels shuffled` to see the gate stop a bad model.
2. **Approve:** when the run has finished, open the new version in SageMaker Studio and approve or reject it.
3. **Deploy or roll back:** in GitHub, open **Actions**, **Deploy model**, **Run workflow**, and enter an approved version number.
4. **Check access and the live version:** `python deployment/check_access.py --version 1`
5. **Triage a ticket:** `python -m app.demo "My parcel has not arrived."`

To see how problems are handled, add `--simulate` with `bad-draft`, `unsafe-draft`, `bedrock-down` or `category-down`.

When you finish, delete the endpoint, guardrail, models, S3 bucket and IAM roles to avoid charges.

## Evidence

| Requirement | Evidence |
|---|---|
| Automated cloud pipeline | [Successful run](evidence/pipeline-good-run.png), [details of both runs](evidence/pipeline-runs.txt) |
| Registration gate and failure test | [Local test](evidence/gate-test.txt), [rejected cloud run](evidence/pipeline-rejected-run.png) |
| Registry, versioning and approval | [Waiting for approval](evidence/model-v1-pending.png), [approved](evidence/model-v1-approved.png) |
| Separate deployment workflow | [Screenshot](evidence/deploy-run.png), [details](evidence/deployment.txt), [workflow run](https://github.com/SaileshSiva/support-ticket-triage/actions/runs/52906937010) |
| Authenticated inference and live version | [Access check](evidence/access-check.png) |
| Rollback | [Technical note](TECHNICAL_NOTE.md#rollback) |
| Foundation model integration | [Screenshot](evidence/triage-normal.png), [section 1](evidence/foundation-model.txt) |
| Output validation | [Section 2](evidence/foundation-model.txt) |
| Personal data protection | [Screenshot](evidence/triage-normal.png), [section 1](evidence/foundation-model.txt) |
| Output safety | [Blocked draft](evidence/triage-blocked.png), [guardrail](evidence/guardrail.png), [sections 3 and 4](evidence/foundation-model.txt) |
| Limit for low confidence | [Comparison of limits](evidence/confidence-limit.txt) |
| Dependency failure | [Bedrock outage](evidence/triage-blocked.png), [sections 5 and 6](evidence/foundation-model.txt) |

## Limits

- The data is synthetic, the test tickets are new wordings of known problems, and the test set was seen while fixing faults in the data. Accuracy on real tickets would probably be lower.
- Before text goes to Bedrock, code masks emails, card and phone numbers, common name patterns, and passwords and PINs that contain digits. The guardrail then masks other names it detects. Some details, such as a password without digits, can still be missed.
- The classifier runs in the same AWS account and receives the original text.
- The promise check catches common wordings, not all of them. This is why an agent reads every draft.

## Contributions

The use case, the design decisions and the release criteria were agreed by me. I set up the AWS account, permissions and guardrail, approved the model, ran the deployment and checked the results. Most of the code and tests, and the first drafts of the documents, were written with the help of Claude, an AI assistant, and I reviewed them. The project uses open-source libraries (listed in `requirements.txt`) and AWS services. No workshop code was reused.
