# ATM Complaint Triage Assistant

An independent internship portfolio project using synthetic complaints and Kotak Mahindra Bank’s published ATM guidance. A support intern identifies the issue, checks who issued the card, and reviews a source-backed next step.

Start with the [product requirements](PRD.md). The [build plan](BUILD_PLAN.md) takes you from the runnable keyword baseline to a trained classifier, local RAG, and a comparison of Jev, DeBERTa and Clef-Flash.

## Start implementation

Begin with Ticket 0 in [BUILD_PLAN.md](BUILD_PLAN.md). Its first check uses only Python and the committed files. Tickets 1–6 introduce the dataset splits, model dependencies and evaluation commands as you build them. Select models on validation data, then use the reserved test cases for the final report.

## Run the starter

From the project directory, use Python 3.10 or newer. The baseline uses the standard library and runs offline.

```bash
python3 starter.py --complaint "The ATM kept my card"
python3 starter.py --complaint "The ATM kept my card" --issuer other
python3 starter.py --check
python3 starter.py --profile
```

The first command asks who issued the card. The second displays a source-backed handoff. The third runs the illustrative acceptance cases. The fourth loads the labelled examples into an in-memory SQLite database and prints class counts. Baseline matching is deliberately literal. Try “the machine swallowed my plastic” to see its limits.

## Project files

| File | Purpose |
|---|---|
| PRD.md | Scope, model choices, user workflow, acceptance criteria and metrics |
| BUILD_PLAN.md | Implementation order, deliverables and interview walkthrough |
| starter.py | Working keyword classification, issuer lookup, SQL profile and fixture runner |
| data/examples.json | Synthetic labelled examples to start data collection |
| data/guidance.json | Reviewed paraphrases with source metadata |
| evaluation/cases.json | Illustrative workflow checks, visible during development |

V0 runs today. V1 compares unigram and bigram logistic regression, V2 compares two local Qwen generators, and V3 compares three zero-shot classifiers. All candidates remain selectable once implemented. Model selection is pending the validation runs. The starter requires no downloads, credentials or bank access.
