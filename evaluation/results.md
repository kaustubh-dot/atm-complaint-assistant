# Results and demo status

These measurements use an AI-authored synthetic dataset. An AI coding assistant labelled the original 12 examples and 129 additional examples, and a separate AI reviewer checked the family assignments. There are 63 demo-only examples and 44/14/20 train/validation/test examples. The dataset and split SHA-256 is `4d101c330ccada518b9f0351b88d00d21aae5b21a57104c274ecef5ea433b06b`. A separate ambiguous-debit development example is used in the V3 comparison. The 20-case issue-classification test split has been evaluated once under the [classification freeze](classification-freeze.json). Held-out drafting and the eight-case portfolio comparison are pending human draft review. The V2 default remains provisional. The original test predates MiniLM and the successful Clef-Flash CUDA run.

| Version / candidate | Validation result | Held-out result | Status |
|---|---|---|---|
| V0 keyword | macro-F1 0.132 on 14 | 0.083 on 20 | Available offline |
| V1 unigram | macro-F1 0.267 on 14 | 0.275 on 20 | Available after training |
| V1 unigram-bigram | macro-F1 0.283 on 14 | 0.204 on 20 | Validation default |
| V2 Qwen 3.5 | 4/4 emitted drafts supported; 5–6/6 outcomes after AI review | Not run | Provisional default; human review pending |
| V2 Qwen 2.5 | 1/1 emitted draft supported; 3/6 outcomes after AI review | Not run | Available; human review pending |
| V3 MiniLM | macro-F1 0.651 on 15; review recall 0.857 | Outside the original frozen comparison | Local CPU candidate |
| V3 DeBERTa | macro-F1 0.945 on 15; review recall 0.857 | 0.799 on 20 | Validation default with a tuned threshold |
| V3 Clef-Flash | macro-F1 0.680 on 15; review recall 0.286 | GPU run used development cases | Local CUDA candidate |

The 15-case V3 comparison includes the same V1 candidate as a reference: macro-F1 0.292 and review recall 1.000. [Classical validation](v1-validation.md), [drafting validation](drafting-validation.md), and [zero-shot validation](v3-validation.md) contain per-class support, failure handling, model revisions, settings, latencies, and identified errors. Draft support judgments were made by an independent GPT-6.2 Sol xhigh subagent, not by a human. The Qwen 3.5 DV04 wording requires a human judgment. On the six gold-passage drafting cases, frozen V1 sent all six inputs to review before generation, including four answerable cases. The strong DeBERTa validation score is measured on the same small sample used to tune its threshold and must not be treated as held-out performance.

For the local writer comparison, the machine was an Intel Core Ultra 9 285 CPU. Llama.cpp build `b12921` ran each Q4_K_M candidate on four threads with a 2048-token context, temperature 0, and up to 100 output tokens. Median warm gold-passage latency was 1,438 ms for Qwen 3.5 and 594 ms for Qwen 2.5. Peak server RSS was 2,357,408 KiB and 1,867,272 KiB respectively, including the runtime and mapped weights. Cold starts and methodology are in the drafting report. The V1 and V3 candidate revisions, threshold and dependency versions are saved in their selection and run records.

On the held-out classification split the gold counts were 6 no cash, 4 partial cash, 5 retained card and 5 review. DeBERTa correctly predicted 5/6, 4/4, 2/5 and 5/5 respectively. All four misses went to review. Median warm inference was 153 ms on the Intel Core Ultra 9 285. The V1 unigram scored higher than the validation-selected unigram-bigram on the test split. The default remains the validation-selected candidate. [Case records and confusion matrices](classification-test.json).

The portfolio development benchmark adds a different task: verify the whole reply. On 16 AI-authored development complaints, the selected DeBERTa plus ranked retrieval and curated reply profile produced 6/9 correct cited replies and correctly sent 2/3 ambiguous issue cases and 3/3 unanswered questions to review. The original V1 profile produced 0/9 correct cited replies. [Routing diagnosis](portfolio/routing.md) · [Retrieval and workflow results](portfolio/retrieval.md).

## End-to-end checks

| Scenario | Result | Observation |
|---|---|---|
| V0 issuer pair | Pass | The same retained-card complaint selects `atm-kotak` and `atm-other` respectively. |
| Missing issuer | Pass | A supported complaint asks which bank issued the card and the screen retains its text. |
| Ambiguous complaint | Pass | V0 routes an unclear debit to review. |
| Missing evidence | Pass | Forced missing guidance routes to review. |
| Local writer failure | Pass | A forced timeout shows the selected curated passage and fallback status. |
| Unavailable classifier | Pass | A missing Clef checkpoint is reported as unavailable with V0 suggested. |
| Clef-Flash on CUDA | Pass | A partial-cash complaint returned the correct issuer guidance and source. |
| Qwen 3.5 issuer smoke | Pass | Both confirmed issuers produced a draft with their correct passage; see the [record](drafting-validation/qwen35-2b-smoke.json). |
| Qwen 2.5 issuer smoke | Observed deferral | The tested input reached the writer, which deferred for both issuers; see the [record](drafting-validation/qwen25-1.5b-smoke.json). |
| Clean V0 UI | Pass | Started from a temporary environment with UI dependencies only and no model server. |

## Walkthrough

The [two-minute walkthrough](../docs/walkthrough.md) reproduces a partial cash case, issuer clarification, editable reply, review route, and an observed error.
