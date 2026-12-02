"""Offline V0 demo. Run python3 starter.py --help for commands."""
import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHRASES = {
    "no_cash": ("no cash", "nothing came out", "slot stayed empty"),
    "partial_cash": ("less cash", "only part", "partial cash"),
    "card_retained": ("kept my card", "card is stuck", "retained my card"),
}


def read_records(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def classify(text):
    normalized = " ".join(text.casefold().split())
    matches = [label for label, phrases in PHRASES.items()
               if any(phrase in normalized for phrase in phrases)]
    return matches[0] if len(matches) == 1 else "review"


def triage(text, issuer, guidance):
    label = classify(text)
    result = dict(label=label, action="review", passage_id=None)
    if not text.strip():
        result.update(action="ask_description", message="Describe the ATM problem.")
    elif label == "review":
        result.update(message="A support intern should review this case.")
    elif issuer == "unknown":
        result.update(action="ask_issuer", message="Which bank issued your card?")
    else:
        passage = next((item for item in guidance if item["issuer"] == issuer), None)
        if passage:
            result.update(action="show_guidance", passage_id=passage["id"],
                          message=passage["text"], source=passage["url"])
        else:
            result.update(message="Applicable guidance is missing. Request review.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--complaint")
    group.add_argument("--check", action="store_true")
    group.add_argument("--profile", action="store_true")
    parser.add_argument("--issuer", choices=("kotak", "other", "unknown"), default="unknown")
    args = parser.parse_args()
    if args.profile:
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE examples (id TEXT PRIMARY KEY, label TEXT, text TEXT, family TEXT)")
            db.executemany("INSERT INTO examples VALUES (:id, :label, :text, :family)",
                           read_records("data/examples.json"))
            for label, count in db.execute("SELECT label, COUNT(*) FROM examples GROUP BY label ORDER BY label"):
                print(label, count)
        return
    guidance = read_records("data/guidance.json")
    if args.check:
        cases = read_records("evaluation/cases.json")
        for case in cases:
            result = triage(case["text"], case["issuer"], guidance)
            for key in ("label", "action", "passage_id"):
                if result[key] != case[key]:
                    raise SystemExit(f"{case['id']} {key}: expected {case[key]}, got {result[key]}")
        print(f"{len(cases)} workflow cases passed")
    else:
        print(json.dumps(triage(args.complaint, args.issuer, guidance), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
