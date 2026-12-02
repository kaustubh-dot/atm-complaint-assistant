# Product requirements · ATM Complaint Triage Assistant

## Objective and audience

A support intern reading “I asked for ₹5,000 and got ₹3,000” needs to recognize a partial dispense and identify where the customer should register the complaint. The product turns a short English description into an issue label, a clarification when needed, and a draft the intern can verify against published guidance. An internship interviewer should be able to follow one case from input to evidence and inspect how often each step succeeds.

## Scope and decisions

Use synthetic English complaints concerning withdrawals at a Kotak ATM. Cover no cash dispensed, partial cash dispensed and card retained. A fourth label sends vague, unrelated or multi-issue complaints to review. Card issuer is a separate user-confirmed field with values kotak, other and unknown. An ATM’s branding alone cannot establish who issued the card.

Deliver a local, single-user demo. The intern owns the final reply. Filing complaints, accessing accounts, determining compensation, handling live customer data and estimating refund dates fall outside the portfolio scope. Use dated, attributed public guidance. Synthetic test performance describes this exercise only. [Kotak ATM guidance](https://www.kotak.bank.in/en/customer-service/grievance-redressal/atm-services.html)

## Versions and experiment design

| Version | Issue classifier | Evidence and reply | Question answered |
|---|---|---|---|
| V0 · runnable baseline | Literal phrase matching | Look up the issuer-specific passage and display its curated wording | How far can simple rules take us? |
| V1 · classical ML | TF-IDF plus logistic regression, unigrams or unigrams + bigrams | Same lookup and wording as V0 | Does training improve recognition of unseen phrasing? |
| V2 · local RAG, portfolio MVP | Freeze the V1 classifier | Retrieve a passage from the dated corpus and give it to either local Qwen candidate to draft a reply | Can a small model turn the appropriate evidence into an accurate, readable reply? |
| V3 · Zero-shot classification | TypeSafe Jev, DeBERTa-v3-base-zeroshot-v2.0, or Cloudflare Clef-Flash | Use the same retrieval and local generator as V2 | Does zero-shot classification improve routing on unfamiliar wording at acceptable latency? |

Build the versions as selectable modes of one application. V1 and V2 share predictions. V2 and V3 share the corpus, generator settings and test cases. For a comparison of drafting alone, supply identical gold passages to the curated response and Qwen. Use pretrained weights for V2 and V3. V1 provides the supervised training exercise. Compare the Qwen3.5-2B candidate with the previously proposed Qwen2.5-1.5B-Instruct on the same development passages before selecting the demo generator. Record memory and latency on the target machine. V3 includes one hosted classifier (Jev) and two local classifiers (DeBERTa and Clef-Flash). Keep their model revisions, adapters and per-case results identifiable. [DeBERTa model](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) · [Clef-Flash model](https://huggingface.co/Cloudflare/clef-flash) · [Jev quickstart](https://docs.typesafe.ai/introduction/quickstart)

### Choosing a default within each version

V0 is a fixed reference. For V1 and V3, choose each version’s default separately by highest validation macro-F1 on the four labels, then review recall, then lower median warm latency. For V2, apply the issuer and unsupported-promise checks first. Among eligible models, choose the highest fraction of cases with a correct, fully supported draft or an appropriate deferral. Break ties by lower median warm latency, then lower peak RAM. Score unwarranted deferrals and runtime failures as unsuccessful cases. Withhold a default if no candidate passes the release checks.

Use identical case IDs within each comparison. Log the dataset, split, prompt, model revision, inference settings and selection rule. Record runtime failures as missed predictions for the gold class. Mark an entirely unavailable candidate as untested and any selection among the others as provisional. Freeze the defaults before a final held-out run. Keep all candidates reproducible and selectable after choosing defaults. The interface should expose the version, requested candidate and actual response path. Report unresolved ties explicitly.


## User journey and acceptance

| Requirement | Observable result |
|---|---|
| Enter one complaint and choose a mode | Empty input prompts for a description. Display the chosen mode and predicted label. Display a score only when the classifier supplies one. |
| Recognize an issue | An unseen example receives one of the four labels. Review takes priority over issuer lookup. |
| Establish who issued the card | For a supported issue with unknown issuer, ask one question. Updating the issuer reuses the complaint. |
| Select applicable evidence | First filter passages by confirmed issuer. With one applicable passage, select it directly. When more passages are added, rank eligible sections by TF-IDF cosine similarity and evaluate the ranking. |
| Draft a reply | Supply the selected passage and issue to the generator. Attach the URL from the retrieved record in application code. Display the supporting text beside the editable draft. |
| Handle missing evidence and dependencies | Missing applicable evidence sends the case to review. If local generation fails, display the curated passage and identify the fallback. If the classifier fails, show the mode as unavailable and allow explicit baseline selection. |
| Compare outcomes | Record mode, case ID, predicted label, passage ID, action, elapsed time and generation status. Keep API secrets outside the repo. Use synthetic examples for hosted calls. |

## Data specification

Each example has a stable ID, a scenario family, synthetic complaint text and a gold label. Use no_cash when zero cash was dispensed, partial_cash when some cash was dispensed but less than requested, and card_retained when the machine kept the card. Use review for unclear, unsupported or multiple issues. The presence of a debit alone leaves the dispense outcome ambiguous. Ask a second reader to label disagreements and document the final rule.

Each guidance record contains a stable passage ID, issuer, page URL, heading, access date and paraphrased text. Verify the live heading before adding or updating a record. Preserve the corpus version with each evaluation. The starter includes two issuer-specific records from one page. This is sufficient to test routing. A retrieval-quality experiment needs more realistic competing passages.

## Measurement and release criteria

1. Grow the seed to a suggested 120 independently worded examples across four labels. Reserve visible fixture families as demo_only. Assign the remaining scenario families to train, validation and test sets roughly 60/20/20, with each class represented in every split. Fit the vectorizer on training text only. Tune thresholds on validation. Keep visible demo fixtures outside the final benchmark.
2. Report class counts, macro-F1, per-class recall, and the confusion matrix against the keyword baseline. Include at least one correct prediction and one error with an explanation. Report review frequency alongside accuracy so excessive deferral is visible.
3. On reviewed, answerable cases, report the fraction retrieving the expected passage first. Count wrong-issuer passages separately. For generated replies, manually mark whether each actionable claim is supported by the displayed passage. Report supported replies divided by evaluated replies and show failures.
4. Require every curated issuer-pair and missing-information check to pass. A wrong issuer or unsupported refund promise in the demo set blocks presenting that mode as ready. Show counts and denominators for the small sample. Publish measured results even when the simpler version wins.
5. Measure median response latency over the same cases on the same machine, separately noting cold start, inference failures and model versions. Treat inference failures as outcomes and include their count in the comparison.

## Deliverable

One runnable Streamlit screen with a mode selector, complaint field, issuer selector, predicted issue, evidence and draft. A short evaluation report should state dataset origin, split method, model settings, metrics and limitations. A two-minute walkthrough should demonstrate a partial dispense, a change of issuer, and a case sent to review.
