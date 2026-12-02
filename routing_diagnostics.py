"""Diagnose the development routing bottleneck using SQLite and a training-only experiment."""

import json
import sqlite3
from pathlib import Path

from sklearn.base import clone
from sklearn.metrics import f1_score

from classifier import load_model, predict
from holdout import digest
from pipeline import triage
from prepare_data import LABELS
from starter import read_records
from train import dataset_revision

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'evaluation' / 'portfolio'
WRITERS = ('qwen35-2b', 'qwen25-1.5b')


def stage(result):
    if result['action'] == 'unavailable':
        return 'classifier unavailable'
    if result['label'] == 'review':
        return 'classifier review'
    if result['action'] == 'ask_issuer':
        return 'issuer missing'
    if not result['passage_id']:
        return 'evidence missing'
    if result['generation_status'] == 'needs_review':
        return 'writer deferred'
    if result['generation_status'] == 'fallback':
        return 'writer fallback'
    return 'reply shown'


def row(suite, case_id, candidate, gold, result, *, answerable=None):
    return dict(suite=suite, case_id=case_id, candidate=candidate, gold_issue=gold,
                answerable=answerable, prediction=result['label'], stage=stage(result),
                has_draft=int(bool(result['draft'])), action=result['action'],
                passage_id=result['passage_id'])


def main():
    split = read_records('data/splits.json')
    examples = read_records('data/examples.json')
    train = [case for case in examples if split[case['id']] == 'train']
    validation = [case for case in examples if split[case['id']] == 'validation']
    selection = read_records('evaluation/v1-selection.json')
    if (selection['dataset_sha256'] != dataset_revision() or
            digest(ROOT / 'models/v1-unigram-bigram.joblib') != selection['candidates']['unigram-bigram']['revision']):
        raise RuntimeError('Baseline does not match the V1 validation selection')
    base = load_model('unigram-bigram')
    balanced = clone(base).set_params(classifier__class_weight='balanced')
    balanced.fit([case['text'] for case in train], [case['label'] for case in train])
    rows = []
    for candidate, model in [('v1-original', base), ('v1-balanced', balanced)]:
        for case in validation:
            # Fix issuer for this conditional stress check so it exposes false routes.
            result = triage(case['text'], 'other', classifier=lambda text: predict(model, text))
            rows.append(row('issue_validation', case['id'], candidate, case['label'], result))
    for writer in WRITERS:
        records = read_records(f'evaluation/drafting-validation/{writer}.json')['cases']
        for case in records:
            answerable = case['expected_outcome'] == 'draft'
            rows.append(row('draft_validation', case['case_id'], writer, case['gold_issue'],
                            case['full_pipeline'], answerable=answerable))
            if writer == WRITERS[0]:
                result = triage(case['complaint'], case['issuer'], 'v1', 'unigram-bigram',
                                classifier=lambda text: predict(balanced, text))
                rows.append(row('draft_validation', case['case_id'], 'v1-balanced:routing-only',
                                case['gold_issue'], result, answerable=answerable))
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE routing (suite, case_id, candidate, gold_issue, answerable, prediction, stage, has_draft, action, passage_id)')
        db.executemany('INSERT INTO routing VALUES (:suite,:case_id,:candidate,:gold_issue,:answerable,:prediction,:stage,:has_draft,:action,:passage_id)', rows)
        queries = []
        for query in (OUT / 'routing.sql').read_text().split(';'):
            if query.strip():
                cursor = db.execute(query)
                queries.append({'columns': [column[0] for column in cursor.description], 'rows': cursor.fetchall()})
    revisions = ['evaluation/v1-selection.json', 'models/v1-unigram-bigram.joblib', 'data/guidance.json',
                 'evaluation/drafting_cases.json', *(f'evaluation/drafting-validation/{w}.json' for w in WRITERS)]
    report = {'dataset_sha256': dataset_revision(), 'inputs_sha256': {p: digest(ROOT / p) for p in revisions},
              'experiment': {'training_cases': len(train), 'class_weight': 'balanced', 'retained': False},
              'cases': rows, 'queries': queries}
    (OUT / 'routing.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Candidate | Macro F1 | Supported issue coverage | Ambiguous correctly routed')
    for candidate in ('v1-original', 'v1-balanced'):
        subset = [r for r in rows if r['candidate'] == candidate]
        gold, pred = [r['gold_issue'] for r in subset], [r['prediction'] for r in subset]
        covered = sum(a == b != 'review' for a, b in zip(gold, pred))
        reviewed = sum(a == b == 'review' for a, b in zip(gold, pred))
        print(f"{candidate} | {f1_score(gold, pred, labels=LABELS, average='macro', zero_division=0):.3f} | {covered}/{sum(g != 'review' for g in gold)} | {reviewed}/{gold.count('review')}")


if __name__ == '__main__':
    main()
