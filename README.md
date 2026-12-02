# ATM Complaint Triage Assistant

An independent internship portfolio project using synthetic complaints and Kotak Mahindra Bank’s published ATM guidance. A support intern identifies the issue, checks who issued the card, and reviews a source-backed next step.

ATM Desk compares a keyword baseline, trained classifiers and two optional local writers. The portfolio workflow combines offline classification, issuer-filtered retrieval and an editable cited reply. See the [product requirements](PRD.md) and [build plan](BUILD_PLAN.md).

![ATM Desk running the partial cash walkthrough with a cited editable reply](docs/atm-desk.png)

[Measured results](evaluation/results.md) · [Two-minute walkthrough](docs/walkthrough.md)

```mermaid
flowchart LR
    A[Synthetic complaint] --> B{Issue recognized?}
    B -- No --> R[Review]
    B -- Yes --> C{Issuer known?}
    C -- No --> I[Ask who issued the card]
    C -- Yes --> D{Applicable passage?}
    D -- No --> R
    D -- Yes --> E[Show cited passage and editable reply]
```

## Run the starter

From the project directory, use Python 3.10 or newer. The baseline uses the standard library and runs offline.

```bash
python3 starter.py --complaint "The ATM kept my card"
python3 starter.py --complaint "The ATM kept my card" --issuer other
python3 starter.py --check
python3 starter.py --profile
```

The first command asks who issued the card. The second displays a source-backed handoff. The third runs the illustrative acceptance cases. The fourth loads the labelled examples into an in-memory SQLite database and prints class counts. Baseline matching is deliberately literal. Try “the machine swallowed my plastic” to see its limits.

## Run the screen

From the project directory, create and activate a Python 3.10+ virtual environment, then install only the dependencies for the modes you need:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ui.txt
streamlit run app.py
```

V0 works with the UI dependencies alone. For V1 and V2, also install `requirements-ml.txt` and run `python train.py`. V2 additionally needs one local Qwen server as described below. For DeBERTa in V3, install `requirements-zeroshot.txt` and its pinned checkpoint. Jev and Clef-Flash have separate optional setup instructions below. Use only synthetic complaints, especially with the hosted Jev adapter. If a model is missing, the interface reports it as unavailable; a local drafting failure uses the displayed curated passage.

## Project files

| File | Purpose |
|---|---|
| PRD.md | Scope, model choices, user workflow, acceptance criteria and metrics |
| BUILD_PLAN.md | Implementation order, deliverables and interview walkthrough |
| starter.py | Working keyword classification, issuer lookup, SQL profile and fixture runner |
| data/examples.json | Synthetic labelled examples to start data collection |
| data/guidance.json | Reviewed paraphrases with source metadata |
| evaluation/cases.json | Illustrative workflow checks, visible during development |

V0 runs offline. V1 compares unigram and bigram logistic regression. V2 has a local drafting adapter and a development comparison, pending human review. V3 has a tested offline DeBERTa candidate; Jev and Clef-Flash remain untested here. The starter requires no downloads, credentials or bank access.

## Train and compare V1

Install `python3 -m venv .venv`, activate it with `source .venv/bin/activate`, then run `pip install -r requirements-ml.txt`. Run `python train.py` and `python evaluate.py --split validation --modes v0 v1`. To compare both V1 configurations explicitly, run `python evaluate.py --split validation --modes v1 --candidates unigram unigram-bigram`. Models are saved locally under the ignored `models/` directory, case-level outputs under `runs/`, and the validation selection under `evaluation/v1-selection.json`. The small synthetic data is not independently human-labelled and must not be interpreted as production performance. Do not use the reserved test split for tuning.

`pipeline.triage(complaint, issuer, mode, candidate)` exposes the shared V0/V1 workflow to Python callers. It reports the prediction, action, evidence, source URL and curated draft. V1 requires the trained model and matching selection manifest; V0 stays available without the ML dependencies.

## Local drafting experiment

V2 uses the validation-selected V1 classifier and one of two local Q4_K_M GGUF writers. Qwen 3.5 is a provisional default based on AI review; human review is still required. Install the ML requirements and train V1 first. The experiment was run on an Intel Core Ultra 9 285 CPU with llama.cpp build `b12921` (commit `08dc1cea9`), four CPU threads, a 2048-token context, temperature 0 and a 100-token output limit. The GGUF files and runtime live in ignored `models/` and are not committed.

The tested files are [Qwen3.5-2B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/main/Qwen3.5-2B-Q4_K_M.gguf) (SHA-256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`) and [qwen2.5-1.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) (SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`). The [official llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) provide the runtime.

Start each model on its own loopback port, for example from the project root:

```bash
models/runtime/llama-b12921/llama-server -m models/Qwen3.5-2B-Q4_K_M.gguf --alias qwen35-2b --host 127.0.0.1 --port 8082 -c 2048 -t 4 --jinja
# In another terminal, while that server is running:
python demo.py --mode v2 --candidate qwen35-2b --issuer other --complaint 'I chose 8000 and received 7000 in notes; where should I complain?'
python evaluate_drafting.py --candidate qwen35-2b
```

To capture peak RSS on Linux, add `--server-pid 12345`, replacing `12345` with the running server's process ID. For Qwen 2.5, use `-m models/qwen2.5-1.5b-instruct-q4_k_m.gguf --alias qwen25-1.5b --port 8081` with the same server options, and pass `--candidate qwen25-1.5b`. The evaluator writes synthetic development records under `runs/` for review. The adapter rejects non-loopback endpoints and falls back to curated guidance when generation fails. Generated replies require review against the displayed evidence. Results and limitations are recorded in [the drafting validation report](evaluation/drafting-validation.md).

## Zero-shot comparison

Install `requirements-zeroshot.txt` alongside the ML dependencies. Download [DeBERTa](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) revision `8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8` into `models/deberta`, including its safetensors weights and tokenizer files. For example, using the installed Hugging Face CLI:

```bash
huggingface-cli download MoritzLaurer/deberta-v3-base-zeroshot-v2.0 --revision 8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8 --local-dir models/deberta --include 'config.json' 'model.safetensors' 'tokenizer.json' 'tokenizer_config.json' 'special_tokens_map.json' 'added_tokens.json' 'spm.model'
python calibrate_deberta.py
python evaluate.py --split validation --modes v3 --candidates jev deberta clef-flash
python demo.py --mode v3 --candidate deberta --issuer unknown --complaint 'The ATM kept my card and dispensed no cash.'
```

The model loads from local files only. Calibration stores the validation threshold and file hashes; evaluation verifies those hashes before loading the model. Jev requires Python 3.11 or newer, `requirements-jev.txt`, `TYPESAFE_API_KEY`, and an explicit `--synthetic` flag for individual demo calls. The hosted model ID is pinned to `jev-1.14.0`.

Clef-Flash has a separate optional dependency list and requires a compatible CUDA runtime. In an environment with `requirements-ml.txt` and `requirements-clef.txt`, download the pinned checkpoint with:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Cloudflare/clef-flash', revision='22b75507981345858dd152fbd9a6f8c0c4068b0a', local_dir='models/clef-flash')"
```

The adapter verifies the pinned source and model-file hashes before executing its model-card runtime. Jev and Clef-Flash are untested in this environment, and DeBERTa's V3 selection is provisional. [Validation results](evaluation/v3-validation.md) include failures and the V1 reference.

## Portfolio comparison

`python routing_diagnostics.py` reproduces the SQLite routing comparison. `python portfolio_eval.py` measures retrieval and the end-to-end curated workflow on development cases. Add `--writers qwen35-2b qwen25-1.5b` with both matching local servers running to record their raw responses. The selected portfolio path in the UI is **V3 · Zero-shot classifier**, **deberta**, and **Ranked ATM guidance** with the cited passage used as the reply. This profile is an explicit alternative to the preserved experiment modes.

## Reserved test evaluation

The issue-only test run is [recorded here](evaluation/classification-test.json). It used `python freeze_evaluation.py --classification-only` before scoring the classifiers. The [manifest](evaluation/classification-freeze.json) identifies the frozen inputs and validation-selected defaults.

Held-out drafting and the reserved portfolio comparison wait for human review of the development drafts. Run `streamlit run review_drafts_app.py` to compare the 12 saved raw outputs with their passages and record a human judgment for each. A complete submission saves `evaluation/drafting-human-review.json` and updates `evaluation/v2-selection.json` using the documented selection order. If no writer is eligible, the default remains null; classification can still be frozen, while held-out drafting remains withheld. A candidate unavailable for every validation case is marked untested and makes any selection provisional. The saved validation reports describe the initial AI review and should be updated after the human review.

The review screen reads the fixed records at `evaluation/drafting-validation/qwen35-2b.json` and `evaluation/drafting-validation/qwen25-1.5b.json`; it does not automatically use newer files under `runs/`. To review a new comparison, preserve the existing records first, then copy the two selected validation runs into those respective archive paths before starting a new review. The two runs must use the same cases, evidence, prompt, classifier revision, and runtime settings. Replacing either record invalidates an earlier human review; frozen records must not be changed.

Run `streamlit run portfolio_review_app.py` to review the raw attempts from the expanded-corpus development run as well. After both reviews, record the original validation reviewer's name and findings with `python freeze_evaluation.py --reviewer "Reviewer name" --review-notes "Review findings"`. This verifies the recorded judgments and their source files, creates `evaluation/freeze.json` once, and hashes the fixed data, selections, prompt, code, and local writer weights. Do not run this command before the review has taken place.

After freezing, run `python portfolio_eval.py --suite reserved` for the independent corpus and routing check. If a writer passed review, run each validation-tested writer once with `python evaluate_drafting.py --split test --candidate qwen35-2b` and the corresponding Qwen 2.5 command. An entirely untested writer must be validated before a held-out attempt. Start the matching local server first. Each candidate's held-out attempt is reserved before execution; failures count and changing freeze-file formatting does not allow a rerun. Drafts still require human claim review after the run. See [results and remaining work](evaluation/results.md).

## Dataset preparation

The original seed examples and additional synthetic examples were labelled by the coding assistant using the definitions in `data/labels.json`. An independent AI reviewer checked the dataset and identified family overlaps that were corrected; the examples have not been independently human-labelled. Family assignments and labels need human review before drawing conclusions from model scores. Demo-only families are excluded from train, validation and test. Generate the fixed seed-42 family assignment with `python3 prepare_data.py --write-splits`, and check the committed assignment and SQLite profiles without changing it with `python3 prepare_data.py --check`.
