# Zero-shot validation

All candidates were requested on the same 15 validation IDs: 14 from the fixed split plus one [supplemental ambiguous debit case](v3-supplemental-cases.json), also scored by the V1 reference. DeBERTa's threshold was selected on these same validation examples, so its validation score is optimistic; the held-out test set has not been run. The dataset and split SHA-256 is `4d101c330ccada518b9f0351b88d00d21aae5b21a57104c274ecef5ea433b06b`. See [per-case records](v3-validation.json), [DeBERTa calibration](deberta-calibration.json), and [selection](v3-selection.json).

| Candidate | Status | Macro-F1 | Review recall | Failures |
|---|---|---:|---:|---:|
| V1 unigram-bigram reference | tested | 0.292 | 1.000 | 0/15 |
| V3 DeBERTa | tested, threshold 0.01435 | 0.945 | 0.857 | 0/15 |
| V3 Jev | untested: no API key configured | — | — | 15/15 unavailable |
| V3 Clef-Flash | untested: no local checkpoint or compatible CUDA runtime | — | — | 15/15 unavailable |

DeBERTa used three independently scored issue hypotheses; zero or multiple scores meeting the validation-selected threshold route to review. Calibration considered all observed score boundaries. Two boundaries tied on the reported metrics; the selected threshold is the midpoint of their identical-prediction interval, reducing sensitivity to rounding. The performance tie remains unresolved. Its scores are not calibrated confidence estimates. DeBERTa is the **provisional** V3 default because the other two candidates could not be tested. Runtime failures remain in per-case rows and are counted as misses, not review predictions. No mocked output appears in these measurements. The checkpoint was loaded from local files with network access disabled for the smoke and benchmark.

Its sole validation error was REVIEW-06, “The ATM screen froze during my transaction.” The gold label is review because the cash outcome is unknown; DeBERTa predicted no_cash. It correctly routed the supplemental ambiguous debit and both dual-issue examples to review.

V2 remains provisional and human review of generated replies is pending. The tiny, AI-labelled synthetic dataset and threshold tuning on validation make these results unsuitable as evidence of real-world performance.
