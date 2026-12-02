# Classical classifier validation

Dataset and split SHA-256: `4d101c330ccada518b9f0351b88d00d21aae5b21a57104c274ecef5ea433b06b`. There are 14 validation examples; the test split was not evaluated. See `v1-selection.json` for the measured selection and timings. The scores below are from the same 14 validation IDs. Training uses only the 44 training records and fits the vectorizer on training text.

| Candidate | Macro-F1 | Review recall | Review frequency |
|---|---:|---:|---:|
| V0 keyword | 0.132 | 0.833 | 13/14 |
| V1 unigram | 0.267 | 1.000 | 12/14 |
| V1 unigram-bigram | 0.283 | 1.000 | 13/14 |

The selected V1 candidate is unigram-bigram by validation macro-F1. Its recall for no-cash and retained-card cases was zero (0/3 and 0/2); its partial-cash recall was 1/3. This is a weak result, not a reliable routing model. The examples were generated and labelled by an AI assistant and independently reviewed by another AI assistant, not human annotators. Scenario families and the tiny validation sample limit the claims that can be made.

On validation example PARTIAL_CASH-23, “I chose 8000 and received 7000 in notes,” V0 returned review and V1 correctly predicted partial_cash. On CARD_RETAINED-09, “A power cut left my card trapped in the terminal,” both returned review although the gold label is card_retained. For the V1 model, the terms `my card`, `terminal`, `the terminal`, and `card` favor card_retained relative to review; `left my` favors review. The model's review intercept (0.625 versus -0.575 for card_retained) offsets those features. These are linear model contributions, not proof of causal understanding. Another validation example with both card retention and no cash triggered V0's no_cash rule while V1 correctly returned review.
