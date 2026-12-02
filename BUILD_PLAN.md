# Build plan

| Milestone | Work | Exit check |
|---|---|---|
| 1. Understand the baseline | Run all four README commands. Inspect the two guidance records. Change only the issuer on an example. | Explain why the issue stays the same while the recommended contact changes. |
| 2. Prepare data | Expand the seed with independent wording, indirect descriptions, amounts, typos and ambiguous cases. Group paraphrases by scenario family. Add a split field. Use SQLite to inspect counts and duplicate text. | Every class appears in every split. Family IDs never cross split boundaries. |
| 3. Train V1 | Use a scikit-learn Pipeline with TfidfVectorizer and LogisticRegression. Compare unigram and bigram features on validation. Keep the test set untouched until configuration is fixed. | Run V0 and V1 on identical held-out inputs. Explain one confusion using the input and the most influential terms. |
| 4. Build local RAG | Load the official Q4_K_M GGUF with a local GGUF runtime such as llama.cpp. Feed the complaint, confirmed issuer and retrieved passage to Qwen. Keep the context short. | Display the reviewed source for every draft. Compare with the curated response using the same passage. Record latency and unsupported claims. |
| 5. Compare Jev | Configure TYPESAFE_API_KEY locally. Use TypeSafe’s Choice primitive with the four label definitions from the PRD. Send the complaint as state. Record model version and the returned probabilities. Keep V2 retrieval and drafting fixed. | Compare Jev and V1 labels on the same cases. Show one disagreement and the human judgment. |
| 6. Present | Add a Streamlit screen around the shared pipeline. Build a small results table using the PRD metrics. | Demonstrate all implemented modes, including review and a missing issuer. Document which version you would choose and why. |

## Drafting prompt for V2 and V3

“Write a short reply for a support intern to review. Use the supplied passage as the sole source of procedural facts. Treat the complaint as the customer's description. If the passage does not answer the procedural question, return NEEDS_REVIEW. Mention only actions supported by the passage.”

Pass the complaint, confirmed issuer and passage in separate named fields. Add the citation from the stored passage metadata after generation. Ask a reviewer to highlight the exact words supporting each action in the draft.

## Interview walkthrough

Use “I requested ₹5,000 and the machine gave me ₹3,000.” Explain the gold label and what a bag-of-words model can miss about amounts. Show the result from the implemented models, including any error. Change the issuer from unknown to other and point to the source of the handoff. End with one held-out error and a change you would test next. Use actual evaluation counts.

## Implementation references

- [TypeSafe quickstart and Choice example](https://docs.typesafe.ai/introduction/quickstart)
- [Official Qwen quantized weights and usage](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
- [Kotak ATM grievance source](https://www.kotak.bank.in/en/customer-service/grievance-redressal/atm-services.html)

## Implementation tickets for coding assistants

Start each session with this instruction, replacing N with the ticket number.

> Read README.md, PRD.md and ticket N in BUILD_PLAN.md. Inspect the current files and run the previous ticket’s exit check. Implement ticket N and its tests. Run its verification commands and python3 starter.py --check. Report changed files, observed results and any unmet exit criteria. Use synthetic inputs. Preserve existing CLI commands.

Paths below are relative to the repo root. Files named in tickets are implementation targets. Create each file in the ticket that introduces it. Run module commands from the repo root using the active virtual environment. Use Python 3.10+ and unittest discovery. Keep scripts, tests and documentation in the same commit as the feature they describe.

### Ticket 0 · Establish a reproducible starting point

1. Read starter.py from classify through triage. Trace case C02 in evaluation/cases.json by hand and predict its label, action and passage ID.
2. Run the README commands. Expect eight passing fixtures and three seed examples per label. Inspect the actual JSON output for each issuer.
3. Create a virtual environment with `python3 -m venv .venv` and activate it with `source .venv/bin/activate`. Use the system Python for V0 if the platform lacks venv support.
4. Add tests/test_routing.py using unittest. Cover an empty guidance list, a complaint mentioning two issues and whitespace-only text. Verify with `python -m unittest discover -s tests -v`.
5. Exit when the original eight cases and the new boundary tests pass. Explain why an empty list produces review on a supported case with known issuer.

### Ticket 1 · Expand and validate the learning dataset

1. Create data/labels.json with the four keys from PHRASES plus its fallback (three issue labels and review). Give each label a definition and one boundary example from the PRD.
2. Extend data/examples.json towards 30 records per label. Use invented single-sentence complaints. Include implicit amounts, spelling mistakes, irrelevant ATM mentions and cases mentioning two issues. Give paraphrases of the same scenario the same family ID. Label a debit with unclear cash outcome as review.
3. Create prepare_data.py. Validate required keys, unique IDs, permitted labels and nonempty values. Normalize case and whitespace for duplicate detection. Flag conflicting duplicate labels for inspection. Keep seed and generated records identifiable with an origin field.
4. Assign whole families to train, validation and test with a fixed seed of 42. Write data/splits.json as a mapping from record ID to split. Check label counts and adjust whole-family assignments if any split lacks a class. Record the split and keep it fixed for comparisons.
5. Add SQL queries for counts by split and label, duplicate normalized texts, and families assigned to multiple splits. Log visible fixture overlap and exclude matching scenario families from the benchmark. Get a second reader to contribute or check unseen examples if available. Record who actually labelled the data.
6. Verify with `python prepare_data.py --check` and tests that inject a duplicate ID and family leakage. Exit when every record has one split, every split covers all four labels and all overlaps have been resolved.

### Ticket 2 · Train and evaluate classical ML

1. Create requirements-ml.txt containing the tested scikit-learn version and any directly imported serialization dependency. Install the dependencies in the virtual environment. Add train.py, evaluate.py and tests/test_classifier.py.
2. Load examples and the saved split. Pass only training text and training labels to a Pipeline of TfidfVectorizer and LogisticRegression. Start with word unigrams, then try unigrams plus bigrams. Use validation macro-F1 to select one configuration. Save the entire fitted pipeline to models/v1.joblib.
3. Implement a predictor returning label and optional score. Keep the four strings identical to data/labels.json. If introducing a low-confidence review threshold, choose it on validation and record coverage as well as macro-F1. Record raw prediction and final route separately.
4. Add `python evaluate.py --split validation --modes v0 v1`. Write per-case predictions to runs/ and print a confusion matrix with fixed label order, per-class support, recall and macro-F1. Include every case in the denominator. Run the frozen configuration once on test for the final report.
5. Verify `python train.py`, the validation command and unit tests. Check that reloading the saved pipeline reproduces the in-memory prediction for a synthetic complaint. Save a short results table with observed values and the dataset revision.
6. Exit when the baseline and trained model have scored identical case IDs and the report discusses at least one disagreement or documents that they agree throughout.

### Ticket 3 · Connect evidence and expose a shared workflow

1. Create pipeline.py. Give it a single entry point accepting complaint, issuer and mode. Return mode, label, score (nullable), action, passage_id, evidence text, source URL, draft, and generation status. Preserve the V0 CLI output and actions.
2. Move shared routing logic from starter.py only after tests cover its behavior. Order decisions as empty input, review classification, unknown issuer, missing evidence, then supported response. Inject a classifier so tests can force a predicted label.
3. Create retrieval.py. Filter by issuer. For the starter corpus, directly select the single matching passage. If adding more sections, store a reviewed heading, paraphrase, URL and date for each, then fit a separate TF-IDF index over those sections. Rank eligible passages against complaint text plus predicted issue. Configure weak matches to return no evidence and validate the cutoff on development examples.
4. Add tests/test_evidence.py. Cover identical text with two issuers, missing guidance, unknown issuer and a deliberately irrelevant section if ranking is enabled. Assert the exact passage ID and URL.
5. Verify `python starter.py --check` and `python -m unittest discover -s tests -v`. Exit when the classifier can change without changing the issuer rules, and the source URL always comes from the selected record.

### Ticket 4 · Implement lightweight local RAG

1. Create local_generation.py. Use the Qwen model card linked above to obtain the Q4_K_M file and start a compatible local llama.cpp server. Record the tested runtime version, filename, hardware, launch command and local endpoint in README.md. Keep the weights in ignored models/.
2. Use the shared V1 classification and retrieval path. Only call the local generator for show_guidance. Send the drafting prompt, complaint, issuer and retrieved passage. Start with temperature zero and a short output limit such as 100 tokens. Set a finite request timeout.
3. On a valid response, attach the stored citation and mark the result generated. On NEEDS_REVIEW, return review. On timeout, empty output or invalid response, return the curated evidence with status fallback. Display which response path ran.
4. Add tests with a fake local client for success, refusal to answer, timeout and empty output. Verify that unknown issuer takes zero generation calls. Then run a real local smoke test for each known issuer.
5. Add a CLI path such as `python demo.py --mode v2 --issuer other --complaint "The ATM kept my card"`. Print evidence, draft, source and status. Verify the exact command in README.md. Exit when a human can trace each procedural claim in both real drafts to its displayed passage. Record local latency.

### Ticket 5 · Add the Jev classifier as a controlled comparison

1. Create jev_classifier.py and a separate optional dependency file for the tested TypeSafe SDK. Follow the official quickstart linked above. Configure the API key through the environment. Keep the installed SDK version and model identifier in the results report.
2. Send synthetic complaint text as state. Build a Choice question asking which one of the four labels describes the issue. Use data/labels.json for criteria. Parse the returned choice, probabilities and confidence according to the installed SDK. Reject unknown labels and malformed responses.
3. Connect mode v3 to this classifier, then reuse the unchanged V2 evidence and drafting functions. On missing credentials, timeout or provider error, mark V3 unavailable and offer the local modes. Log only synthetic case IDs, result fields and timing.
4. Add tests/test_jev.py with a fake provider. Check all four labels, missing key, invalid choice and timeout. With authorized credentials, perform one synthetic live call and record whether it succeeded. Clearly label mocked results and count failed live calls in any comparison.
5. Extend evaluate.py to accept v3. Verify `python evaluate.py --split validation --modes v1 v3` with configured access. Report disagreements, latency, completed cases and failures on the same sample. Offline tests should still pass with no key.

### Ticket 6 · Assemble the demo and publish measured results

1. Create app.py using Streamlit. Add the four mode choices, a complaint text area, issuer selector and Run button. Render the issue, action, evidence, linked source, draft and fallback status. Preserve complaint text while the user supplies an issuer.
2. Add a separate UI dependency file and README setup commands. Verify `streamlit run app.py` from a fresh environment configured with the documented dependencies. Check V0 with the local model server stopped and the Jev key absent.
3. Create evaluation/results.md. Record data revision, test counts, hardware, model revisions, classification metrics, retrieval counts, human-reviewed reply support and typical latencies. Mark unrun modes explicitly. Include observed errors, who reviewed the drafts and the limits of a synthetic benchmark.
4. Run the issuer pair, ambiguous complaint and missing-evidence scenarios end to end. Check a forced local fallback and a hosted provider failure. Mark each result as pass or fail with a short observation.
5. Finish with the interview walkthrough above. Update the README with working commands and a status line per mode. Publish only synthetic examples, code, dependency specs and measured summaries.
