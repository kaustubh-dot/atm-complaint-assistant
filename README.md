# ATM Desk

Triage synthetic ATM complaints, confirm who issued the card, and inspect the source behind an editable reply. Classifiers and optional draft writers run locally. Source links appear next to the passage they support.

![ATM Desk displaying a partial cash decision and its cited editable reply](docs/atm-desk.png)

[Measured results](evaluation/results.md) · [Two-minute walkthrough](docs/walkthrough.md) · [Build plan](BUILD_PLAN.md)

## Run

Use Python 3.10 or newer. The keyword mode works offline with only the UI dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ui.txt
streamlit run app.py
```

The CLI baseline uses the standard library:

```bash
python starter.py --check
python starter.py --complaint "The ATM kept my card" --issuer other
```

| Mode | Issue classifier | Reply |
|---|---|---|
| V0 | Keywords | Curated passage |
| V1 | Unigram or unigram-bigram logistic regression | Curated passage |
| V2 | Validation-selected V1 | Optional local Qwen draft with curated fallback |
| V3 | Local DeBERTa, MiniLM or Clef-Flash | Optional local Qwen draft with curated fallback |

Entering a complaint with an unknown issuer prompts for clarification. Select the bank that issued the card, even if a different bank operates the ATM. The screen keeps the original complaint when the issuer changes. **Evidence settings** switches from the original issuer lookup to ranked retrieval across the expanded guidance and can keep the cited passage as the reply.

```mermaid
flowchart LR
    A[Complaint] --> B{Issue recognized?}
    B -- No --> R[Manual review]
    B -- Yes --> C{Issuer known?}
    C -- No --> I[Ask who issued the card]
    C -- Yes --> D{Applicable passage?}
    D -- No --> R
    D -- Yes --> E[Show source and editable reply]
```

## Local classifiers

Install the classical dependencies for V1 or V2, then train V1. The saved split keeps scenario families separate. Use the validation set to compare candidates.

```bash
pip install -r requirements-ml.txt
python train.py
python evaluate.py --split validation --modes v0 v1
```

DeBERTa and MiniLM share the CPU runtime in `requirements-zeroshot.txt`. Download the checkpoint files once, then run offline. The calibration records include the model revision, file hashes, issue hypotheses and validation-selected threshold.

```bash
pip install -r requirements-ml.txt -r requirements-zeroshot.txt

huggingface-cli download MoritzLaurer/deberta-v3-base-zeroshot-v2.0 \
  --revision 8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8 --local-dir models/deberta \
  --include 'config.json' 'model.safetensors' 'tokenizer.json' 'tokenizer_config.json' \
    'special_tokens_map.json' 'added_tokens.json' 'spm.model'

huggingface-cli download cross-encoder/nli-MiniLM2-L6-H768 \
  --revision f3b1e8aac2451320dfe2ce56673b3f2ec63e6f03 --local-dir models/minilm \
  --include 'config.json' 'model.safetensors' 'tokenizer.json' 'tokenizer_config.json' \
    'special_tokens_map.json' 'merges.txt' 'vocab.json'

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python evaluate.py \
  --split validation --modes v3 --candidates deberta minilm
```

The supplied thresholds reproduce the saved comparison. To recalibrate a candidate using only the development cases, run `python calibrate_deberta.py --candidate deberta` or `python calibrate_deberta.py --candidate minilm`.

MiniLM is the fastest V3 candidate tested on CPU and is licensed under Apache-2.0. DeBERTa remains the V3 default based on macro-F1. [MiniLM model card](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/tree/f3b1e8aac2451320dfe2ce56673b3f2ec63e6f03) · [DeBERTa model card](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) · [Validation comparison](evaluation/v3-validation.md)

### Clef-Flash on CUDA

The pinned checkpoint uses about 19.1 GB of disk space. The BF16 run on an RTX 4000 Ada reserved 17.84 GiB in PyTorch. The adapter verifies the checkpoint files before loading. Use a separate environment with a compatible NVIDIA driver. [Clef-Flash model card](https://huggingface.co/Cloudflare/clef-flash) · [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/#v2110)

```bash
python3 -m venv models/runtime/clef-venv
source models/runtime/clef-venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-ml.txt -r requirements-clef.txt

python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download

manifest = json.loads(Path('evaluation/clef-manifest.json').read_text())
snapshot_download(manifest['model'], revision=manifest['revision'],
                  allow_patterns=list(manifest['sha256']), local_dir='models/clef-flash')
PY

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python evaluate.py \
  --split validation --modes v3 --candidates clef-flash
```

Download both CPU checkpoints above and pass `--candidates deberta minilm clef-flash` for the full comparison. For the UI, also install `requirements-ui.txt`, start Streamlit from this CUDA environment, and choose Clef-Flash under V3.

## Local drafting

Use a Q4_K_M GGUF from [Qwen 3.5](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) or [Qwen 2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) and a compatible [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12921). Keep the files under `models/`. The measured runs use build `b12921-08dc1cea9`, CPU inference, four threads and a 2048-token context.

```bash
llama-server -m models/Qwen3.5-2B-Q4_K_M.gguf --alias qwen35-2b \
  --host 127.0.0.1 --port 8082 -c 2048 -t 4 --jinja
```

For Qwen 2.5, use `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`, alias `qwen25-1.5b`, and port 8081. From another terminal, run:

```bash
python demo.py --mode v3 --candidate deberta --retrieval ranked --curated \
  --issuer other --complaint "The ATM gave me less cash than I requested. Where do I report it?"
```

Omit `--curated` to enable the default local writer, or select a writer with `--generator-candidate`. The UI and CLI keep the cited passage available when generation fails. The [writer report](evaluation/drafting-validation.md) records checkpoint hashes, peak RSS and warm latency.

## Evidence and evaluation

- `python routing_diagnostics.py` runs the SQLite diagnosis on the saved development cases. [Query and case records](evaluation/portfolio/routing.md)
- `python portfolio_eval.py --writers qwen35-2b qwen25-1.5b` measures the full workflow with both local servers running. Omit `--writers` for a curated-only comparison. [Retrieval and reply results](evaluation/portfolio/retrieval.md)
- The [20-case classification test record](evaluation/classification-test.json) is tied to its original [freeze](evaluation/classification-freeze.json) and [code revision](https://github.com/kaustubh-dot/atm-complaint-assistant/tree/bd03a737a920e31485e6a720d241cd3501c55d12). MiniLM was added afterward and has development results only. Use a fresh set for a new held-out classification comparison.
- Held-out drafting and the reserved end-to-end check await human claim review. Run `streamlit run review_drafts_app.py` for the gold-passage outputs and `streamlit run portfolio_review_app.py` for the expanded-corpus outputs. After both are reviewed, `python freeze_evaluation.py --reviewer "Name" --review-notes "Findings"` verifies the saved evidence. Run `python portfolio_eval.py --suite reserved` and `python evaluate_drafting.py --split test --candidate qwen35-2b` or `qwen25-1.5b` for each eligible, validation-tested writer. If writers tied or none passed, the drafting comparison remains withheld.

Run the automated checks with `python -m unittest discover -s tests -v`. Synthetic input files and dated public source records are under `data/`. Model weights, cached environments and transient runs are ignored by Git.
