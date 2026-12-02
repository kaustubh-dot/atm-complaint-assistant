# Local zero-shot validation

All candidates use the same 15 development cases, including one supplemental unclear-debit complaint. DeBERTa and MiniLM thresholds were tuned on those cases. [Per-case records](v3-validation.json) · [Selection](v3-selection.json)

| Candidate | Macro-F1 | Review recall | Median warm latency | Unavailable |
|---|---:|---:|---:|---:|
| V1 unigram-bigram reference | 0.292 | 1.000 | 0.46 ms | 0/15 |
| V3 DeBERTa | 0.945 | 0.857 | 154 ms | 0/15 |
| V3 MiniLM | 0.651 | 0.857 | 28 ms | 0/15 |
| V3 Clef-Flash | — | — | — | 15/15 |

DeBERTa and MiniLM use the same three issue hypotheses. A single score above threshold routes to its issue, and zero or multiple matches go to review. The saved thresholds are 0.01435 for DeBERTa and 0.59760 for MiniLM. The CPU runs used four threads on an Intel Core Ultra 9 285. Score magnitudes differ between models. [DeBERTa calibration](deberta-calibration.json) · [MiniLM calibration](minilm-calibration.json)

DeBERTa remains the provisional default. Clef-Flash could not run because the local CUDA checkpoint was unavailable. MiniLM entered after the original freeze and has development results only. The [original classification report](classification-test.json) remains tied to its earlier revision.

MiniLM sent four supported cases to review and mislabeled the supplemental unclear-debit complaint as partial cash. DeBERTa sent that supplemental complaint to review. Both outcomes are recorded by case ID in the saved validation run.
