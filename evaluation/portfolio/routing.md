# Routing diagnosis

The original V1 classifier sent all four answerable drafting cases to review. Both saved writer runs therefore stopped at classification on the same four complaints. Issuer was known in all four. The writer comparison with gold evidence is a separate experiment.

The selected V1 model used the original 44 training examples. The experiment refit the same model using inverse class-frequency weights. It used the same 14 issue-validation cases and the same four answerable drafting complaints.

| Measurement | Original V1 | Class-balanced V1 |
|---|---:|---:|
| Issue macro-F1 | 0.283 | 0.586 |
| Supported issues classified correctly | 1/8 | 5/8 |
| Ambiguous complaints correctly sent to review | 6/6 | 3/6 |
| Ambiguous complaints shown a reply with issuer fixed to other | 0/6 | 3/6 |
| Answerable drafting cases stopped at classification | 4/4 | 4/4 |

On CARD_RETAINED-09, the balanced model recognized a card trapped during a power cut. On REVIEW-18, “Someone used my card without my permission,” the same weighting shifted the prediction from review to card retained. The text describes unauthorized use and never says an ATM kept the card. Two dual-issue cases also received a supported-label prediction. The original V1 stays in place because reweighting recovered none of the answerable drafting cases and introduced these false routes.

The [SQLite queries](routing.sql) and [case rows with grouped results](routing.json) contain the issuer-controlled diagnosis and each saved writer's stage. Class-balanced drafting rows are a routing-only probe with no writer call. The [reserved set](reserved-cases.json) has eight fictional complaints authored by a separate GPT-6.2 Sol xhigh agent before it read the repository or saw predictions. It has no human-contributed cases and remains outside training, calibration, prompt changes, and development scoring.
