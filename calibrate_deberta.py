"""Tune a local NLI model’s multi-issue threshold on validation families only."""
import argparse
import hashlib
import json
import math
import statistics
import time

from sklearn.metrics import f1_score, recall_score
from prepare_data import LABELS, load
from train import dataset_revision
from zeroshot_classifier import CHECKPOINTS, HYPOTHESES, NLIClassifier, ROOT, route_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=CHECKPOINTS, default='deberta')
    checkpoint = CHECKPOINTS[parser.parse_args().candidate]
    splits = load('data/splits.json')
    cases = [r for r in load('data/examples.json') if splits[r['id']] == 'validation']
    cases += [r for r in load('evaluation/v3-supplemental-cases.json') if r['split'] == 'validation']
    start = time.perf_counter()
    classifier = NLIClassifier(checkpoint.directory)
    load_ms = (time.perf_counter() - start) * 1000
    rows = []
    for case in cases:
        start = time.perf_counter()
        try:
            scores, status, error = classifier.scores(case['text']), 'ok', None
        except Exception as exc:
            scores, status, error = None, 'unavailable', f'{type(exc).__name__}: {exc}'
        rows.append({'case_id': case['id'], 'gold': case['label'], 'scores': scores, 'status': status,
                     'error': error, 'elapsed_ms': (time.perf_counter() - start) * 1000})
    if not any(r['scores'] for r in rows):
        raise SystemExit(f'{checkpoint.model_id} failed on every validation case; no threshold selected')
    gold = [r['gold'] for r in rows]
    candidates = []
    boundaries = {0.0, 1.0}
    for row in rows:
        if row['scores'] is not None:
            for score in row['scores'].values():
                boundaries.add(score)
                if score < 1:
                    boundaries.add(math.nextafter(score, 1.0))
    for threshold in sorted(boundaries):
        predicted = [route_scores(r['scores'], threshold) if r['scores'] is not None else '__unavailable__' for r in rows]
        candidates.append({'threshold': threshold,
            'macro_f1': float(f1_score(gold, predicted, labels=LABELS, average='macro', zero_division=0)),
            'review_recall': float(recall_score(gold, predicted, labels=['review'], average='macro', zero_division=0)),
            'review_frequency': predicted.count('review') / len(predicted)})
    best_metric = max((c['macro_f1'], c['review_recall']) for c in candidates)
    tied = [c for c in candidates if (c['macro_f1'], c['review_recall']) == best_metric]
    chosen = min(tied, key=lambda c: (abs(c['threshold'] - .5), c['threshold']))
    # Use the midpoint of the selected constant-prediction interval rather
    # than a score boundary, reducing sensitivity to inference roundoff.
    def predictions_at(threshold):
        return [route_scores(r['scores'], threshold) if r['scores'] is not None else '__unavailable__' for r in rows]
    selected_predictions = predictions_at(chosen['threshold'])
    equivalent = [c['threshold'] for c in tied if predictions_at(c['threshold']) == selected_predictions]
    midpoint = (min(equivalent) + max(equivalent)) / 2
    if predictions_at(midpoint) == selected_predictions:
        chosen = dict(chosen, threshold=midpoint)
    files = {}
    for name in checkpoint.files:
        p = checkpoint.directory / name
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        files[name] = h.hexdigest()
    supplemental_path = ROOT / 'evaluation' / 'v3-supplemental-cases.json'
    supplemental_sha256 = hashlib.sha256(supplemental_path.read_bytes()).hexdigest()
    warm_times = [r['elapsed_ms'] for r in rows[1:] if r['status'] == 'ok']
    result = {'dataset_sha256': dataset_revision(), 'supplemental_sha256': supplemental_sha256, 'split': 'validation', 'model_id': checkpoint.model_id,
              'model_revision': checkpoint.revision, 'file_sha256': files, 'hypotheses': HYPOTHESES,
              'threshold': chosen['threshold'], 'selection_rule': 'macro-F1, review recall; tied boundaries nearest 0.5, then midpoint of equivalent predictions',
              'tied_thresholds': [c['threshold'] for c in tied], 'threshold_results': candidates,
              'load_ms': load_ms, 'first_case_ms': rows[0]['elapsed_ms'] if rows[0]['status'] == 'ok' else None,
              'median_warm_ms': statistics.median(warm_times) if warm_times else None,
              'cases': rows}
    path = ROOT / checkpoint.calibration_path
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'threshold': chosen, 'tied_thresholds': result['tied_thresholds'], 'file': str(path)}, indent=2))


if __name__ == '__main__':
    main()
