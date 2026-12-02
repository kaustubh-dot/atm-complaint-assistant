# Build plan

| Milestone | Work | Exit check |
|---|---|---|
| 1. Understand the baseline | Run all four README commands. Inspect the two guidance records. Change only the issuer on an example. | Explain why the issue stays the same while the recommended contact changes. |
| 2. Prepare data | Expand the seed with independent wording, indirect descriptions, amounts, typos and ambiguous cases. Group paraphrases by scenario family. Store split assignments in data/splits.json. Use SQLite to inspect counts and duplicate text. | Every class appears in every split. Family IDs never cross split boundaries. |
| 3. Train V1 | Use a scikit-learn Pipeline with TfidfVectorizer and LogisticRegression. Compare unigram and bigram features on validation. Keep the test set untouched until configuration is fixed. | Run V0 and V1 on identical held-out inputs. Explain one confusion using the input and the most influential terms. |
| 4. Build local RAG | Load the selected Q4_K_M GGUF with a local GGUF runtime such as llama.cpp. Feed the complaint, confirmed issuer and retrieved passage to Qwen. Keep the context short. | Display the reviewed source for every draft. Compare with the curated response using the same passage. Record latency and unsupported claims. |
| 5. Compare zero-shot classifiers | Run Jev, DeBERTa and Clef-Flash on the same four-way task. Keep V2 retrieval and drafting fixed. | Compare V1 and V3 on identical cases, including unclear and multi-issue complaints. |
| 6. Present | Add a Streamlit screen around the shared pipeline. Build a small results table using the PRD metrics. | Demonstrate all implemented modes, including review and a missing issuer. Document which version you would choose and why. |

## Drafting prompt for V2 and V3

“Write a short reply for a support intern to review. Use the supplied passage as the sole source of procedural facts. Treat the complaint as the customer's description. If the passage does not answer the procedural question, return NEEDS_REVIEW. Mention only actions supported by the passage.”

Pass the complaint, confirmed issuer and passage in separate named fields. Add the citation from the stored passage metadata after generation. Ask a reviewer to highlight the exact words supporting each action in the draft.

## Interview walkthrough

Use “I requested ₹5,000 and the machine gave me ₹3,000.” Explain the gold label and what a bag-of-words model can miss about amounts. Show the result from the implemented models, including any error. Change the issuer from unknown to other and point to the source of the handoff. End with one held-out error and a change you would test next. Use actual evaluation counts.

## Candidate and scoring contract

Use these identifiers in CLI arguments, saved results and the UI. V0 has keyword. V1 has unigram and unigram-bigram. V2 has qwen25-1.5b and qwen35-2b. V3 has jev, deberta and clef-flash. Make the candidate an explicit pipeline argument alongside mode. An omitted candidate may use a recorded default once selection is complete. Reject an identifier from a different version.

Save one row per requested case and candidate with split, case ID, mode, candidate, revision, status, prediction or draft, passage ID and elapsed milliseconds. In a failed classification call, record an unavailable prediction distinct from review. Compute macro-F1 over the four gold labels, preserving that case as a miss. In a failed drafting call, the UI may show curated guidance. Score the attempted generation as a failure. A review counts as a successful drafting outcome only when the case specifies review. Record cold-start and warm timings separately. Apply the selection order in the PRD and persist the chosen candidate IDs with the validation results.

For Ticket 6, test the offline starter in a clean environment first. Install only the extras for the selected modes. A missing hosted key or incompatible local runtime disables that adapter. Keep classical ML training and the other candidate evaluations runnable independently.

## Implementation references

- [Local zero-shot DeBERTa and usage](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0)
- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B) and [Unsloth GGUF files](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/main)
- [Qwen2.5 comparison weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
- [Kotak ATM grievance source](https://www.kotak.bank.in/en/customer-service/grievance-redressal/atm-services.html)

## Implementation tickets for coding assistants

Start each session with this instruction, replacing N with the ticket number.

> Read README.md, PRD.md and ticket N in BUILD_PLAN.md. Inspect the current files and run the previous ticket’s exit check (for Ticket 0, run the README commands). Implement ticket N and its tests. Run its verification commands and python3 starter.py --check. Report changed files, observed results and any unmet exit criteria. Use synthetic inputs. Preserve existing CLI commands.

Paths below are relative to the repo root. Files named in tickets are implementation targets. Create each file in the ticket that introduces it. Run module commands from the repo root using the active virtual environment. Use Python 3.10+ and unittest discovery. Keep scripts, tests and documentation in the same commit as the feature they describe.

### Ticket 0 · Establish a reproducible starting point

1. Read starter.py from classify through triage. Trace case C02 in evaluation/cases.json by hand and predict its label, action and passage ID.
2. Run the README commands. Expect eight passing fixtures and three seed examples per label. Inspect the actual JSON output for each issuer.
3. Create a virtual environment with `python3 -m venv .venv` and activate it with `source .venv/bin/activate`. Use the system Python for V0 if the platform lacks venv support.
4. Add tests/test_routing.py using unittest. Cover an empty guidance list, a complaint mentioning two issues and whitespace-only text. Verify with `python -m unittest discover -s tests -v`.
5. Exit when the original eight cases and the new boundary tests pass. Explain why an empty list produces review on a supported case with known issuer.

### Ticket 1 · Expand and validate the learning dataset

1. Create data/labels.json with exactly four keys: no_cash, partial_cash, card_retained and review. Give each label a definition and one boundary example from the PRD.
2. Extend data/examples.json towards 30 records per label. Use invented single-sentence complaints. Include implicit amounts, spelling mistakes, irrelevant ATM mentions and cases mentioning two issues. Give paraphrases of the same scenario the same family ID. Label a debit with unclear cash outcome as review.
3. Create prepare_data.py. Validate required keys, unique IDs, permitted labels and nonempty values. Normalize case and whitespace for duplicate detection. Flag conflicting duplicate labels for inspection. Keep seed and generated records identifiable with an origin field.
4. Tag families duplicated or paraphrased in the visible demo fixtures as demo_only. Assign remaining whole families to train, validation and test with a fixed seed of 42. Write data/splits.json as a mapping from record ID to split. Check label counts and adjust whole-family assignments if any split lacks a class. Record the split and keep it fixed for comparisons.
5. Add SQL queries for counts by split and label, duplicate normalized texts, and families assigned to multiple splits. For example, S07 and C01 share the exact card-retention complaint. Verify the entire associated family is demo_only. Keep these rows in the seed and out of fitting, selection and final scoring. Get a second reader to contribute or check unseen examples if available. Record who actually labelled the data.
6. Generate assignments with `python prepare_data.py --write-splits`. Verify without rewriting them using `python prepare_data.py --check` and tests that inject a duplicate ID and family leakage. Exit when every record has one split, train, validation and test each cover all four labels and all overlaps have been resolved.

### Ticket 2 · Train and evaluate classical ML

1. Create requirements-ml.txt containing the tested scikit-learn version and any directly imported serialization dependency. Install the dependencies in the virtual environment. Add train.py, evaluate.py and tests/test_classifier.py.
2. Load examples and the saved split. Pass only training text and training labels to a Pipeline of TfidfVectorizer and LogisticRegression. Start with word unigrams, then try unigrams plus bigrams. Use validation macro-F1 to select one configuration. Save both pipelines under distinct filenames and record which one is the validation default.
3. Implement a predictor returning label and optional score. Keep the four strings identical to data/labels.json. If introducing a low-confidence review threshold, choose it on validation and record coverage as well as macro-F1. Record raw prediction and final route separately.
4. Add `python evaluate.py --split validation --modes v0 v1`. Write per-case predictions to runs/ and print a confusion matrix with fixed label order, per-class support, recall and macro-F1. Include every case in the denominator. Reserve test execution for Ticket 6 after all selections are frozen.
5. Verify `python train.py`, the validation command and unit tests. Check that reloading the saved pipeline reproduces the in-memory prediction for a synthetic complaint. Save a short results table with observed values and the dataset revision.
6. Exit when the baseline and trained model have scored identical case IDs and the report discusses at least one disagreement or documents that they agree throughout.

### Ticket 3 · Connect evidence and expose a shared workflow

1. Create pipeline.py. Give it a single entry point accepting complaint, issuer and mode. Return mode, label, score (nullable), action, passage_id, evidence text, source URL, draft, and generation status. Preserve the V0 CLI output and actions.
2. Move shared routing logic from starter.py only after tests cover its behavior. Order decisions as empty input, review classification, unknown issuer, missing evidence, then supported response. Inject a classifier so tests can force a predicted label.
3. Create retrieval.py. Filter by issuer. For the starter corpus, directly select the single matching passage. If adding more sections, store a reviewed heading, paraphrase, URL and date for each, then fit a separate TF-IDF index over those sections. Rank eligible passages against complaint text plus predicted issue. Configure weak matches to return no evidence and validate the cutoff on development examples.
4. Add tests/test_evidence.py. Cover identical text with two issuers, missing guidance, unknown issuer and a deliberately irrelevant section if ranking is enabled. Assert the exact passage ID and URL.
5. Verify `python starter.py --check` and `python -m unittest discover -s tests -v`. Exit when the classifier can change without changing the issuer rules, and the source URL always comes from the selected record.

### Ticket 4 · Implement lightweight local RAG

Before loading weights, create evaluation/drafting_cases.json. Use synthetic scenario families reserved for validation and test. Store case ID, family, split, complaint, confirmed issuer, gold passage ID, expected outcome (draft or review), required action and any unsupported claim to watch for. For example, a request for an exact refund date paired with atm-other should yield review because that passage only identifies the issuing bank as the contact. Include straightforward answerable cases for each issuer as well. Keep test cases sealed until Ticket 6. Score the writers on identical gold inputs, then run the full pipeline separately to detect upstream routing errors.

1. Create local_generation.py. Download Qwen3.5-2B-Q4_K_M.gguf from the linked Unsloth release (1.28 GB on disk). Use text-only input, non-thinking mode and a short context such as 2048 tokens. Load the file and start a compatible local llama.cpp server. Record the tested runtime version, filename, hardware, launch command and local endpoint in README.md. Keep the weights in ignored models/.
2. Use the shared V1 classification and retrieval path. Only call the local generator for show_guidance. Send the drafting prompt, complaint, issuer and retrieved passage. Start with temperature zero and a short output limit such as 100 tokens. Set a finite request timeout.
3. On a valid response, attach the stored citation and mark the result generated. On NEEDS_REVIEW, return review. On timeout, empty output or invalid response, return the curated evidence with status fallback. Display which response path ran.
4. Add tests with a fake local client for success, refusal to answer, timeout and empty output. Verify that unknown issuer takes zero generation calls. Then run a real local smoke test for each known issuer.
5. Add a CLI path such as `python demo.py --mode v2 --issuer other --complaint "The ATM kept my card"`. Print evidence, draft, source and status. Verify the exact command in README.md. Exit when a human can trace each procedural claim in both real drafts to its displayed passage. Record local latency.

6. Compare Qwen3.5-2B with Qwen2.5-1.5B-Instruct Q4_K_M on identical development inputs and gold passages. Include both issuers, requests for refund dates the passage cannot answer, and inputs with distracting details. Count supported replies, wrong-issuer advice, unsupported promises and appropriate review outcomes. Report peak RAM and median warm latency. Select the V2 default using the eligibility checks, supported-outcome rate and tie breakers in the PRD. Expose both generators through a candidate argument. Keep the curated reply available if neither passes the PRD checks.

### Ticket 5 · Compare three zero-shot classifiers

1. Create zeroshot_classifier.py with a separate optional dependency file for the tested PyTorch, Transformers and tokenizer dependencies. Load MoritzLaurer/deberta-v3-base-zeroshot-v2.0 through the zero-shot-classification pipeline on CPU. Pin the tested revision. Cache the model once and confirm the subsequent smoke test works offline.
2. Map the three supported labels to clear hypotheses, e.g. “The ATM dispensed some but less than the requested cash.” Use a plain hypothesis template such as "{}". Set multi_label=True so multiple supported issues can score highly. Keep the raw per-issue scores.
3. Choose a score threshold on validation. Exactly one passing issue gives its label. Zero or multiple passing issues give review. Include ambiguous debit-only cases, unrelated requests and dual issues. Record threshold and review recall. Scores require validation before any confidence claim.
4. Add tests/test_zeroshot.py with injected scores for one, zero and two matches. Test a missing model cache. Mark the mode unavailable on load failure and let the user select V1. Smoke-test the actual checkpoint separately.
5. Add jev_classifier.py. Use the TypeSafe SDK Choice question with the four canonical labels and shared issue definitions. Read TYPESAFE_API_KEY from the environment and send only synthetic complaints. Validate the choice, save the model identifier and probabilities, and expose credential or service failures as unavailable. [TypeSafe quickstart](https://docs.typesafe.ai/introduction/quickstart)
6. Add clef_classifier.py. Follow the pinned Clef-Flash model card’s local inference example for a text-only choice. Use the same four options and definitions as Jev. Map its choice to the shared prediction record. Log revision, runtime, latency and returned scores. [Clef-Flash model card](https://huggingface.co/Cloudflare/clef-flash)
7. Implement a candidate selector with identifiers jev, deberta and clef-flash. Reuse V2 retrieval and its frozen generator. Add adapter tests for valid choices, invalid or missing outputs and unavailable backends. Run one real smoke case per available adapter before benchmarking. An unavailable adapter keeps its result row and status. Continue with the remaining adapters. Keep mocked outcomes out of the score table.
8. Extend evaluate.py with a candidates option. Run `python evaluate.py --split validation --modes v3 --candidates jev deberta clef-flash`. Verify each candidate has a result or an explicit failure per case. Rank candidates within V3 using the PRD rules. Include V1 as a reference row. Store the default and keep the other options runnable for later comparisons.

### Ticket 6 · Assemble the demo and publish measured results

1. Create app.py using Streamlit. Add the four mode choices and a candidate selector within each applicable mode, a complaint text area, issuer selector and Run button. Render the issue, action, evidence, linked source, draft and fallback status. Preserve complaint text while the user supplies an issuer.
2. Add a separate UI dependency file and README setup commands. Verify `streamlit run app.py` from a fresh environment configured with the documented dependencies. Check V0 with the local model server stopped and the V3 checkpoint unavailable.
3. Freeze candidate revisions, defaults, thresholds, prompt and dataset revision. Run evaluate.py on the test split once per frozen candidate. Run the held-out drafting cases through both writers and record the reviewer’s decisions. Preserve the validation-selected defaults when reporting test results. Create evaluation/results.md. Record data revision, test counts, hardware, model revisions, classification metrics, retrieval counts, human-reviewed reply support and typical latencies. Include one row per version and candidate. Record validation selection and held-out results in separate columns. Mark unrun candidates explicitly. Include observed errors, who reviewed the drafts and the limits of a synthetic benchmark.
4. Run the issuer pair, ambiguous complaint and missing-evidence scenarios end to end. Check a forced local fallback and an unavailable classifier checkpoint. Mark each result as pass or fail with a short observation.
5. Finish with the interview walkthrough above. Update the README with working commands and a status line per mode. Publish only synthetic examples, code, dependency specs and measured summaries.

## Résumé-ready release

**Release question.** Given an unseen synthetic ATM complaint, can a support intern identify the issue, find the applicable instruction and produce a supported next step? Measure the share of answerable cases that complete that entire workflow and the share of ambiguous cases correctly sent to review. Run Tickets 7–9 as the portfolio phase. Keep V0–V3 and their candidate selectors for comparison.

### Ticket 7 · Diagnose routing and build an independent check

1. Read the development reports produced by Tickets 2–6. Trace every answerable development case that went to review. Distinguish a classifier error from a missing issuer, missing evidence and an unnecessary writer deferral. Retain the original predictions as the baseline.
2. Use SQLite to answer three questions on development records. Which issues are most often missed? At which stage do answerable cases stop? How many ambiguous cases receive a draft? Group by candidate and gold issue. Include counts and denominators. Save the queries alongside the resulting table.
3. Make one targeted improvement suggested by those errors. For example, if ordinary retained-card wording is missing from training, add independently phrased training examples. Record what changed and rerun the same development comparison. Check the effect on both answerable-case coverage and ambiguous-case review.
4. Ask a second person to write a small, separate set of fictional complaints before seeing model outputs. Include denial of cash, partial cash, retained cards and genuinely unclear reports. Record expected issue, issuer if given, and expected action. Resolve unclear labels before scoring. Preserve the existing split and keep the new set out of training, prompt changes and model selection.
5. Exit with a before-and-after development table, one explained error and the new cases reserved for a final check. If independent examples are unavailable, identify who authored the cases and qualify the résumé claim accordingly.

### Ticket 8 · Evaluate source retrieval and the complete reply

1. Extend the two issuer passages with distinct, relevant instructions from dated public bank materials. Include different questions for the same issuer, such as where to register a complaint and which ATM identifier to provide. Verify each instruction against its source, and record the URL, heading and access date. Add an unanswered question such as an individual customer's exact refund date.
2. Keep issuer filtering. Within eligible passages compare the existing first-match lookup with a simple TF-IDF ranker. For each evaluation question, record acceptable passage IDs or that no passage answers it. Report correct first passage as a count over answerable cases, and appropriate review on unanswered cases.
3. Have a human review both writers’ saved development drafts against their evidence. Record unsupported claims, unnecessary deferrals and wrong-issuer instructions. Select defaults per version under the PRD rules. Report unavailable candidates explicitly and retain their adapters.
4. Freeze the selected configuration and revised corpus before the portfolio test. Follow the project's held-out procedure for that revision. If a previous release has used its test cases, use a fresh untouched set to assess any subsequent changes. Run the full path from raw complaint to displayed action. Keep isolated writer scores beside the end-to-end results.
5. Exit with a results table giving baseline and selected configurations, issue macro-F1, retrieval hits, correct cited replies per answerable case, appropriate review per ambiguous case, and median response time on named hardware. Count a failed call or unnecessary deferral as a missed answer. Show numerator and denominator beside each rate.

### Ticket 9 · Package the evidence for an interview

1. Give the README a short problem statement, a screenshot of an actual run, a diagram of the decision flow and a link to the measured results at the same revision. Verify the documented baseline and selected available workflow from a clean checkout.
2. Prepare a two-minute walkthrough around a partial withdrawal. Show the input, predicted issue, issuer question, selected passage, and editable reply. Follow with a case requiring review and a real observed error. A short recording can let a reviewer inspect the result without downloading weights.
3. Write a résumé bullet using the actual sample size, dataset origin, evaluation split and one measured outcome. If the baseline wins, report that result. For any model that could not be evaluated, name the missing dependency beside its status.
4. Exit when a reviewer can reproduce a case, trace one résumé number to its case-level records, and identify where the system fails. Public hosting, additional model families and LLM fine-tuning are optional future experiments.
