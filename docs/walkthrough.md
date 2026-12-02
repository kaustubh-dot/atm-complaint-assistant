# Two-minute walkthrough

Open ATM Desk with `streamlit run app.py`. Use synthetic text throughout.

| Time | What to show |
|---|---|
| 0:00–0:20 | Select **V3 · Zero-shot classifier** and **deberta**. Under **Evidence settings**, choose **Ranked ATM guidance** and keep the cited passage as the reply. Start with the issuer set to **Not sure**. |
| 0:20–0:50 | Enter “The ATM gave me less cash than I requested. Where do I report it?” Run triage. The predicted issue is **Partial cash dispensed**, and the app asks who issued the card. Change the issuer to **Another bank** and run again. |
| 0:50–1:15 | Show `atm-other`, open the source, and edit the reply. Change the issuer to **Card issuer at kotak.com** and rerun to show the passage that applies when that bank issued the card. |
| 1:15–1:35 | Try “The ATM kept my card and gave me no cash in the same transaction.” Multiple issues lead to review. |
| 1:35–2:00 | Keep the issuer from the previous step and enter development case `pd12`: “I got a debit alert after trying the ATM. I do not remember if the machine paid out.” The expected action is review. DeBERTa predicts no cash and shows `atm-kotak`. Then show the end-to-end counts and their denominators. |

## Résumé bullet

> Built an ATM complaint triage demo that combined an offline DeBERTa classifier with issuer-filtered TF-IDF retrieval and returned correct cited replies for 6 of 9 answerable cases in a 16-case AI-authored synthetic development benchmark.

The 6 comes from the `correct_cited_reply` entries under `deberta-ranked-curated` in the [case-level record](../evaluation/portfolio/development-results.json). MiniLM runs on CPU with a local checkpoint. Clef-Flash requires its pinned checkpoint and compatible CUDA runtime. See the [measured results](../evaluation/results.md) for backend status and the remaining human review.

For an error from the original held-out classification set, look up `CARD_RETAINED-12`. DeBERTa sent it to review, one of three retained-card misses. The saved run contains the prediction and all class counts. [Held-out classification record](../evaluation/classification-test.json)
