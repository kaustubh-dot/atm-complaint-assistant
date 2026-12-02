"""Train V1 on training families; choose its default on validation only."""
import hashlib
import json
import statistics
import time
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline

from classifier import CANDIDATES, ROOT, predict
from prepare_data import LABELS, load, validate_examples, validate_splits


def dataset_revision():
    h = hashlib.sha256()
    for name in ('data/examples.json', 'data/splits.json'):
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def main():
    rows, splits = load('data/examples.json'), load('data/splits.json')
    errors = validate_examples(rows, load('evaluation/cases.json')) + validate_splits(rows, splits)
    if errors:
        raise SystemExit('\n'.join(errors))
    train = [r for r in rows if splits[r['id']] == 'train']
    validation = [r for r in rows if splits[r['id']] == 'validation']
    models = ROOT / 'models'
    models.mkdir(exist_ok=True)
    reports = {}
    gold = [r['label'] for r in validation]
    for candidate in CANDIDATES:
        try:
            reports[candidate] = train_candidate(candidate, train, validation, gold, models)
        except Exception as exc:
            (models / f'v1-{candidate}.joblib').unlink(missing_ok=True)
            reports[candidate] = {'status': 'untested', 'error': f'{type(exc).__name__}: {exc}'}
    available = [c for c in CANDIDATES if reports[c]['status'] in ('ok', 'partial_failure')]
    ranking = sorted(available, key=lambda c: (-reports[c]['macro_f1'], -reports[c]['review_recall'], reports[c]['median_warm_ms'] if reports[c]['median_warm_ms'] is not None else float('inf')))
    tied = len(ranking) > 1 and all(reports[ranking[0]][k] == reports[ranking[1]][k] for k in ('macro_f1', 'review_recall', 'median_warm_ms'))
    result = {'dataset_sha256': dataset_revision(), 'selection_split': 'validation',
              'selection_rule': 'macro F1, review recall, median warm latency',
              'default': None if tied or not ranking else ranking[0],
              'selection_status': 'tied' if tied else 'untested' if not ranking else 'provisional' if len(available) < len(CANDIDATES) else 'selected',
              'candidates': reports}
    path = ROOT / 'evaluation' / 'v1-selection.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


def train_candidate(candidate, train, validation, gold, models):
        ngrams = (1, 1) if candidate == 'unigram' else (1, 2)
        model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=ngrams)),
                          ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
        model.fit([r['text'] for r in train], [r['label'] for r in train])
        path = models / f'v1-{candidate}.joblib'
        joblib.dump(model, path)
        sample = 'The ATM retained my card.'
        if predict(model, sample) != predict(joblib.load(path), sample):
            raise RuntimeError('Saved classifier did not reproduce its in-memory prediction')
        predictions, times = [], []
        for row in validation:
            start = time.perf_counter()
            try:
                label, _ = predict(model, row['text'])
                elapsed = (time.perf_counter() - start) * 1000
            except Exception:
                label, elapsed = '__unavailable__', None
            times.append(elapsed)
            predictions.append(label)
        failures = predictions.count('__unavailable__')
        warm_times = [t for t in times[1:] if t is not None]
        return {
            'status': 'untested' if failures == len(validation) else 'partial_failure' if failures else 'ok',
            'failures': failures, 'revision': hashlib.sha256(path.read_bytes()).hexdigest(),
            'scikit_learn': sklearn.__version__, 'ngram_range': list(ngrams),
            'macro_f1': float(f1_score(gold, predictions, labels=LABELS, average='macro', zero_division=0)),
            'review_recall': float(recall_score(gold, predictions, labels=['review'], average='macro', zero_division=0)),
            'review_frequency': predictions.count('review') / len(predictions),
            'first_prediction_ms': times[0], 'median_warm_ms': statistics.median(warm_times) if warm_times else None,
            'cases': len(validation),
        }


if __name__ == '__main__':
    main()
