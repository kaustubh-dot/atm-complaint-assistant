# Retrieval and complete replies

The expanded corpus contains five issuer-scoped passages. The registration and ATM ID instructions come from [Kotak ATM services](https://www.kotak.bank.in/en/customer-service/grievance-redressal/atm-services.html). The transaction-date and fallback-location fields come from [Kotak’s ATM complaint form](https://www.kotak.bank.in/content/dam/Kotak/Customer-Service/grievance-bank-services/atm_grievance_redressal_complaint_form.pdf#page=1). Records in [the corpus](../../data/portfolio_guidance.json) store the heading, URL, paraphrase and access date. The original two passages still back the legacy path.

The 16 AI-authored development cases comprise nine answerable cases, six that should go to review, and one that should ask for the issuer. In isolation, retrieval uses the gold issuer and considers only supported issue labels with a known issuer. This leaves nine answerable questions and three unanswered questions. First-match lookup retrieved the expected first passage on **5/9** and abstained on **0/3**. Ranked TF-IDF retrieved **9/9** and abstained on **3/3**. The ranker uses cosine similarity over the issuer's eligible passages, a cutoff of 0.12, and an explicit refund-timing deferral. The cutoff was the highest tested value preserving both best counts on development. Two of the three abstentions depend on the refund-timing rule.

| Full workflow | Issue macro-F1 | Correct source | Correct cited reply | Ambiguous issue review | Unanswered question review | Issuer clarification | Median warm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original V1, first passage, curated reply | 0.079 | 0/9 | 0/9 | 3/3 | 3/3 | 0/1 | 0.49 ms |
| DeBERTa, ranked passage, curated reply | 0.583 | 6/9 | 6/9 | 2/3 | 3/3 | 0/1 | 200 ms |
| DeBERTa, ranked passage, Qwen 3.5 | 0.583 | 6/9 | Human scoring pending | 2/3 | 3/3 | 0/1 | 349 ms |
| DeBERTa, ranked passage, Qwen 2.5 | 0.583 | 6/9 | Human scoring pending | 3/3 | 3/3 | 0/1 | 171 ms |

A curated reply counts as correct only when the issue, action, issuer, acceptable passage, URL and verbatim draft all match. Both writer variants use the same DeBERTa classifier and the same retrieval path. Qwen 3.5 emitted six drafts across all 16 cases, including one for an ambiguous case that was routed incorrectly. Qwen 2.5 emitted three. The [case-level results](development-results.json) preserve raw emitted drafts, deferrals, corpus and configuration hashes, first-case latency and median warm latency on an Intel Core Ultra 9 285. Failed calls and unnecessary deferrals never count as correct replies. Compare the separate [gold-passage writer runs](../drafting-validation.md) to distinguish writing quality from upstream routing.

The selected portfolio profile is DeBERTa with ranked retrieval and a curated reply. Its misses include three retained-card complaints that stop at classification and a debit-only complaint (`pd12`) that receives a no-cash label and a reply. This opt-in profile leaves the V0–V3 defaults available. The eight-case portfolio set is reserved until the human draft review and portfolio freeze.
