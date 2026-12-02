"""Validate synthetic examples and maintain reproducible family-level splits."""
import argparse
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("no_cash", "partial_cash", "card_retained", "review")
SPLITS = ("train", "validation", "test")


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def normalize(text):
    return " ".join(text.casefold().split())


def validate_examples(rows, fixtures):
    errors = []
    if not isinstance(rows, list) or not isinstance(fixtures, list):
        return ["Examples and fixtures must be lists"]
    ids = set()
    by_text = defaultdict(list)
    families = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            errors.append("Each example must be an object")
            continue
        invalid = False
        for key in ("id", "family", "label", "text", "origin"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                errors.append(f"Missing or empty {key}: {row.get('id')}")
                invalid = True
        if not isinstance(row.get("demo_only"), bool):
            errors.append(f"Invalid demo_only: {row.get('id')}")
            invalid = True
        if invalid:
            continue
        if row.get("id") in ids:
            errors.append(f"Duplicate ID: {row.get('id')}")
        ids.add(row.get("id"))
        if row.get("label") not in LABELS:
            errors.append(f"Invalid label: {row.get('id')}")
        if isinstance(row.get("text"), str):
            by_text[normalize(row["text"])].append(row)
        families[row.get("family")].append(row)
    fixture_texts = {normalize(case["text"]) for case in fixtures if isinstance(case, dict) and isinstance(case.get("text"), str)}
    for text, group in by_text.items():
        if len({row.get("label") for row in group}) > 1:
            errors.append(f"Conflicting duplicate labels: {text}")
        if len({row["family"] for row in group}) > 1:
            errors.append(f"Duplicate text in multiple families: {text}")
        if text in fixture_texts and any(not row.get("demo_only") for row in group):
            errors.append(f"Fixture overlap not demo_only: {text}")
    for family, group in families.items():
        if len({row.get("demo_only") for row in group}) > 1:
            errors.append(f"Inconsistent demo_only family: {family}")
    return errors


def make_splits(rows):
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    assignments = {}
    randomizer = random.Random(42)
    # Allocate families by their label signature, keeping all paraphrases together.
    strata = defaultdict(list)
    for family, group in families.items():
        if group[0]["demo_only"]:
            for row in group:
                assignments[row["id"]] = "demo_only"
        else:
            strata[tuple(sorted({r["label"] for r in group}))].append(family)
    for signature in sorted(strata):
        family_ids = sorted(strata[signature])
        randomizer.shuffle(family_ids)
        n = len(family_ids)
        train_end = min(max(round(n * .6), 1), n - 2) if n >= 3 else round(n * .6)
        validation_end = min(max(round(n * .8), train_end + 1), n - 1) if n >= 3 else round(n * .8)
        for index, family in enumerate(family_ids):
            split = "train" if index < train_end else "validation" if index < validation_end else "test"
            for row in families[family]:
                assignments[row["id"]] = split
    # Preserve a distinct dual-issue incident for the held-out evaluation.
    for row in families.get('no-cash-reboot', []):
        assignments[row['id']] = 'test'
    # Repair missing coverage by moving whole families only when their source
    # retains every label. Prefer the move that fills the most gaps.
    while True:
        counts = Counter((assignments[row['id']], row['label']) for row in rows if not row['demo_only'])
        missing = {(split, label) for split in SPLITS for label in LABELS if not counts[split, label]}
        if not missing:
            break
        moves = []
        for family, group in families.items():
            if group[0]['demo_only'] or family == 'no-cash-reboot':
                continue
            source = assignments[group[0]['id']]
            sizes = Counter(row['label'] for row in group)
            if any(counts[source, label] <= n for label, n in sizes.items()):
                continue
            for target in SPLITS:
                gain = sum((target, label) in missing for label in sizes)
                if target != source and gain:
                    moves.append((-gain, family, target))
        if not moves:
            break  # validate_splits reports any coverage gaps for manual repair.
        _, family, target = min(moves)
        for row in families[family]:
            assignments[row['id']] = target
    return dict(sorted(assignments.items()))


def validate_splits(rows, assignments):
    errors = []
    if not isinstance(assignments, dict):
        return ["Split assignments must be an object"]
    ids = {r["id"] for r in rows}
    if set(assignments) != ids:
        errors.append(f"Split IDs differ: missing={sorted(ids - set(assignments))}, extra={sorted(set(assignments) - ids)}")
    families = defaultdict(set)
    texts = defaultdict(set)
    counts = Counter()
    for row in rows:
        split = assignments.get(row["id"])
        if not isinstance(split, str):
            errors.append(f"Invalid split for {row['id']}: {split}")
            continue
        if split not in (*SPLITS, "demo_only"):
            errors.append(f"Invalid split for {row['id']}: {split}")
        if (split == "demo_only") != row["demo_only"]:
            errors.append(f"Demo assignment mismatch: {row['id']}")
        families[row["family"]].add(split)
        texts[normalize(row["text"])].add(split)
        counts[split, row["label"]] += 1
    for family, splits in families.items():
        if len(splits) > 1:
            errors.append(f"Family leakage: {family} {sorted(str(s) for s in splits)}")
    for text, splits in texts.items():
        if len(splits) > 1:
            errors.append(f"Duplicate text across splits: {text}")
    for split in SPLITS:
        for label in LABELS:
            if not counts[split, label]:
                errors.append(f"Missing class {label} in {split}")
    return errors


def print_profile(rows, assignments):
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE examples (id TEXT, family TEXT, label TEXT, normalized TEXT, split TEXT)")
        db.executemany("INSERT INTO examples VALUES (?, ?, ?, ?, ?)",
                       [(r['id'], r['family'], r['label'], normalize(r['text']), assignments[r['id']]) for r in rows])
        for title, query in [
            ("Counts by split and label", "SELECT split, label, COUNT(*) FROM examples GROUP BY split, label ORDER BY split, label"),
            ("Duplicate normalized texts", "SELECT normalized, COUNT(*) FROM examples GROUP BY normalized HAVING COUNT(*) > 1"),
            ("Families in multiple splits", "SELECT family, COUNT(DISTINCT split) FROM examples GROUP BY family HAVING COUNT(DISTINCT split) > 1"),
        ]:
            print(title + ':')
            for result in db.execute(query):
                print('  ' + ' | '.join(map(str, result)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write-splits', action='store_true')
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows, fixtures = load('data/examples.json'), load('evaluation/cases.json')
    errors = validate_examples(rows, fixtures)
    if errors:
        raise SystemExit('\n'.join(errors))
    path = ROOT / 'data/splits.json'
    assignments = make_splits(rows) if args.write_splits else load('data/splits.json')
    errors = validate_splits(rows, assignments)
    if errors:
        raise SystemExit('\n'.join(errors))
    if args.write_splits:
        path.write_text(json.dumps(assignments, indent=2) + '\n', encoding='utf-8')
    print_profile(rows, assignments)
    print(f'Validated {len(rows)} examples.')


if __name__ == '__main__':
    main()
