# Local zero-shot validation

All candidates use the same 15 development cases, including one supplemental unclear-debit complaint. DeBERTa and MiniLM thresholds were tuned on those cases. [Per-case records](v3-validation.json) · [Selection](v3-selection.json)

| Candidate | Macro-F1 | Review recall | Median warm latency | Unavailable |
|---|---:|---:|---:|---:|
| V1 unigram-bigram reference | 0.292 | 1.000 | 0.50 ms | 0/15 |
| V3 DeBERTa | 0.945 | 0.857 | 181 ms | 0/15 |
| V3 MiniLM | 0.651 | 0.857 | 26 ms | 0/15 |
| V3 Clef-Flash | 0.680 | 0.286 | 111 ms | 0/15 |

DeBERTa and MiniLM use the same three issue hypotheses. A single score above threshold routes to its issue, and zero or multiple matches go to review. The saved thresholds are 0.01435 for DeBERTa and 0.59760 for MiniLM. The NLI models ran on four threads on an Intel Core Ultra 9 285. Clef-Flash chose among four options using its typed-choice head. Score magnitudes differ between models. [DeBERTa calibration](deberta-calibration.json) · [MiniLM calibration](minilm-calibration.json)

Clef-Flash ran offline in BF16 on an NVIDIA RTX 4000 Ada with PyTorch 2.11.0, CUDA 12.8, and Transformers 5.10.2. It used the standard PyTorch implementation for Qwen's linear attention. Cold load, including checkpoint verification, took 7.60 s. The first prediction took 376 ms. Peak PyTorch allocation was 17.82 GiB and peak reservation was 17.84 GiB. An end-to-end smoke case recognized partial cash and returned the cited issuer guidance.

DeBERTa remains the validation-selected default. Clef-Flash classified all eight supported cases correctly and sent two of seven review cases to review. It assigned an issue to five review cases, including both dual-issue cases. The earlier held-out classification run was made when Clef-Flash was unavailable and before MiniLM was added. [Original classification report](classification-test.json)

MiniLM sent four supported cases to review and mislabeled the supplemental unclear-debit complaint as partial cash. DeBERTa sent that supplemental complaint to review. Both outcomes are recorded by case ID in the saved validation run.
