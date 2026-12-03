"""Compare V0 and V1 on a saved split, preserving every requested case."""
import argparse
import hashlib
import importlib.metadata
import json
import statistics
import time
from datetime import datetime, timezone

from sklearn.metrics import confusion_matrix, f1_score, recall_score

from classifier import CANDIDATES, ROOT, load_model, predict
from prepare_data import LABELS, load
from starter import classify
from train import dataset_revision
from v3_classifier import CANDIDATES as V3_CANDIDATES, load_candidate


def evaluate(rows, mode, candidate, expected_revision=None):
    if (mode == 'v0' and candidate != 'keyword') or (mode == 'v1' and candidate not in CANDIDATES) or mode not in ('v0', 'v1'):
        raise ValueError('Candidate does not belong to mode')
    model = None
    error = None
    started = time.perf_counter()
    if mode == 'v1':
        try:
            path = ROOT / 'models' / f'v1-{candidate}.joblib'
            if expected_revision and hashlib.sha256(path.read_bytes()).hexdigest() != expected_revision:
                raise ValueError('Model artifact does not match the validation manifest')
            model = load_model(candidate)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    cold_load_ms = (time.perf_counter() - started) * 1000
    records = []
    for row in rows:
        start = time.perf_counter()
        try:
            if error:
                raise RuntimeError(error)
            label, score = (classify(row['text']), None) if mode == 'v0' else predict(model, row['text'])
            status = 'ok'
        except Exception as exc:
            label, score, status = None, None, 'unavailable'
            error_message = f'{type(exc).__name__}: {exc}'
        elapsed = (time.perf_counter() - start) * 1000
        records.append(dict(case_id=row['id'], mode=mode, candidate=candidate, status=status,
                            prediction=label, raw_prediction=label, score=score,
                            gold=row['label'], passage_id=None, elapsed_ms=elapsed,
                            error=error_message if status != 'ok' else None))
    return records, cold_load_ms


def report(records):
    # A sentinel outside the four labels remains a false negative for its gold class.
    gold = [r['gold'] for r in records]
    pred = [r['prediction'] if r['prediction'] is not None else '__unavailable__' for r in records]
    matrix = confusion_matrix(gold, pred, labels=(*LABELS, '__unavailable__'))
    recalls = recall_score(gold, pred, labels=LABELS, average=None, zero_division=0)
    return {'macro_f1': float(f1_score(gold, pred, labels=LABELS, average='macro', zero_division=0)),
            'support': {label: gold.count(label) for label in LABELS},
            'recall': dict(zip(LABELS, map(float, recalls))),
            'confusion_labels': [*LABELS, '__unavailable__'],
            'confusion_matrix': matrix.tolist(),
            'review_frequency': pred.count('review') / len(pred) if pred else 0,
            'failures': pred.count('__unavailable__')}


def evaluate_v3(rows, candidate):
    from zeroshot_classifier import CHECKPOINTS
    from clef_classifier import REVISION as CLEF_REVISION
    revision = CHECKPOINTS[candidate].revision if candidate in CHECKPOINTS else CLEF_REVISION
    predictor, error = None, None
    started = time.perf_counter()
    try:
        predictor, revision = load_candidate(candidate)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    cold_load_ms = (time.perf_counter() - started) * 1000
    records = []
    for row in rows:
        started = time.perf_counter()
        try:
            if error:
                raise RuntimeError(error)
            label, score, scores = predictor(row['text'])
            if label not in LABELS:
                raise ValueError('Invalid predicted label')
            status, message = 'ok', None
        except Exception as exc:
            label, score, scores, status = None, None, None, 'unavailable'
            message = f'{type(exc).__name__}: {exc}'
        records.append(dict(case_id=row['id'], mode='v3', candidate=candidate, status=status,
                            prediction=label, raw_prediction=label, score=score, scores=scores,
                            gold=row['label'], passage_id=None, elapsed_ms=(time.perf_counter()-started)*1000,
                            error=message, revision=getattr(predictor, 'revision', revision)))
    return records, cold_load_ms


def rank_v3(summaries):
    available = [c for c in V3_CANDIDATES if summaries[f'v3/{c}']['status'] != 'untested']
    def key(c):
        row = summaries[f'v3/{c}']
        latency = row['median_warm_ms'] if row['median_warm_ms'] is not None else float('inf')
        return (-row['macro_f1'], -row['recall']['review'], latency)
    ranked = sorted(available, key=key)
    tied = [c for c in ranked if key(c) == key(ranked[0])] if ranked else []
    return ranked, tied if len(tied) > 1 else []


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, choices=('validation', 'test'))
    parser.add_argument('--modes', nargs='+', required=True, choices=('v0', 'v1', 'v3'))
    parser.add_argument('--candidates', nargs='+')
    args = parser.parse_args()
    classification_manifest = None
    if args.split == 'test':
        from holdout import require_classification_frozen
        try:
            classification_manifest = require_classification_frozen()
        except (RuntimeError, OSError, ValueError) as exc:
            parser.error(str(exc))
    if len(args.modes) != len(set(args.modes)) or (args.candidates and len(args.candidates) != len(set(args.candidates))):
        parser.error('Modes and candidates must not be repeated')
    allowed = ({'keyword'} if 'v0' in args.modes else set()) | (set(CANDIDATES) if 'v1' in args.modes else set()) | (set(V3_CANDIDATES) if 'v3' in args.modes else set())
    if args.candidates and any(c not in allowed for c in args.candidates):
        parser.error('Each candidate must belong to one of the requested modes')
    requested_v1 = [c for c in (args.candidates or []) if c in CANDIDATES]
    requested_v3 = [c for c in (args.candidates or []) if c in V3_CANDIDATES]
    selection_path = ROOT / 'evaluation' / 'v1-selection.json'
    selection = load('evaluation/v1-selection.json') if ('v1' in args.modes or 'v3' in args.modes) and selection_path.exists() else None
    v3_path = ROOT / 'evaluation' / 'v3-selection.json'
    v3_selection = load('evaluation/v3-selection.json') if v3_path.exists() else None
    if selection and selection['dataset_sha256'] != dataset_revision():
        raise SystemExit('Dataset changed since training; retrain before evaluation.')
    if 'v1' in args.modes and not requested_v1 and (not selection or not selection.get('default')):
        parser.error('V1 has no selected default; specify a candidate explicitly')
    if 'v3' in args.modes and not requested_v3 and (not v3_selection or not v3_selection.get('default')):
        parser.error('V3 has no selected default; specify candidates explicitly')
    outputs, summaries = [], {}
    from choice_classifier import CRITERIA, INSTRUCTIONS
    from zeroshot_classifier import CHECKPOINTS, HYPOTHESES
    from clef_classifier import MODEL_ID as CLEF_MODEL, REVISION as CLEF_REVISION
    settings = {}
    for candidate, checkpoint in CHECKPOINTS.items():
        calibration_path = ROOT / checkpoint.calibration_path
        settings[candidate] = {
            'model': checkpoint.model_id, 'revision': checkpoint.revision,
            'threshold': load(checkpoint.calibration_path)['threshold'] if calibration_path.exists() else None,
            'hypotheses': HYPOTHESES, 'hypothesis_template': '{}', 'multi_label': True,
            'device': 'cpu', 'threads': 4, 'local_files_only': True,
            'torch': package_version('torch'), 'transformers': package_version('transformers'),
        }
    settings['clef-flash'] = {'model': CLEF_MODEL, 'revision': CLEF_REVISION, 'instructions': INSTRUCTIONS,
                             'criteria': CRITERIA, 'device': 'cuda', 'torch': package_version('torch'),
                             'transformers': package_version('transformers')}
    modes = list(args.modes)
    if args.split == 'validation' and 'v3' in modes and 'v1' not in modes and selection and selection.get('default'):
        modes.append('v1')  # V1 reference on the same case IDs.
    if args.split == 'test':
        from holdout import reserve
        pairs = []
        for mode in modes:
            candidates = ['keyword'] if mode == 'v0' else (requested_v1 or [selection['default']]) if mode == 'v1' else (requested_v3 or [v3_selection['default']])
            pairs.extend(f'{mode}/{candidate}' for candidate in candidates)
        try:
            reserve('classification', pairs, manifest=classification_manifest)
        except (RuntimeError, OSError) as exc:
            parser.error(str(exc))
    splits = load('data/splits.json')
    rows = [r for r in load('data/examples.json') if splits[r['id']] == args.split]
    if 'v3' in args.modes and args.split == 'validation':
        rows += [r for r in load('evaluation/v3-supplemental-cases.json') if r['split'] == 'validation']
    for mode in modes:
        candidates = ['keyword'] if mode == 'v0' else (requested_v1 or [selection['default']]) if mode == 'v1' else (requested_v3 or [v3_selection['default']])
        for candidate in candidates:
            expected_revision = selection.get('candidates', {}).get(candidate, {}).get('revision') if selection and mode == 'v1' else None
            if mode == 'v3':
                records, load_ms = evaluate_v3(rows, candidate)
                revision = None
                if candidate == 'clef-flash' and any(record['status'] == 'ok' for record in records):
                    import torch
                    device = torch.cuda.get_device_properties()
                    settings[candidate].update(gpu=device.name, cuda=torch.version.cuda, dtype='bfloat16',
                                               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                               peak_reserved_bytes=torch.cuda.max_memory_reserved())
            else:
                records, load_ms = evaluate(rows, mode, candidate, expected_revision)
                revision_path = ROOT / ('starter.py' if mode == 'v0' else f'models/v1-{candidate}.joblib')
                revision = hashlib.sha256(revision_path.read_bytes()).hexdigest() if revision_path.exists() else None
            for record in records:
                if mode != 'v3':
                    record['revision'] = revision
                record.update(split=args.split, dataset_sha256=dataset_revision(),
                              inference_settings=settings.get(candidate, {'threshold': None, 'classifier': candidate}))
            outputs.extend(records)
            summary = report(records)
            summary['status'] = 'untested' if records and summary['failures'] == len(records) else 'partial_failure' if summary['failures'] else 'ok'
            warm_times = [r['elapsed_ms'] for r in records[1:] if r['status'] == 'ok']
            summary.update(cold_load_ms=load_ms,
                           first_case_ms=records[0]['elapsed_ms'] if records and records[0]['status'] == 'ok' else None,
                           median_warm_ms=statistics.median(warm_times) if warm_times else None)
            summaries[f'{mode}/{candidate}'] = summary
    if args.split == 'validation' and set(requested_v3) == set(V3_CANDIDATES):
        ranked, tied = rank_v3(summaries)
        chosen = None if tied or not ranked else ranked[0]
        v3_result = {'dataset_sha256': dataset_revision(), 'selection_split': 'validation', 'default': chosen,
                     'supplemental_sha256': hashlib.sha256((ROOT / 'evaluation/v3-supplemental-cases.json').read_bytes()).hexdigest(),
                     'tied_candidates': tied,
                     'selection_status': 'tied' if tied else 'untested' if not ranked else 'provisional' if len(ranked) < len(V3_CANDIDATES) else 'selected',
                     'selection_rule': 'macro F1, review recall, median warm latency',
                     'candidates': {c: summaries[f'v3/{c}'] for c in V3_CANDIDATES}}
        v3_path.write_text(json.dumps(v3_result, indent=2) + '\n', encoding='utf-8')
    run = {'dataset_sha256': dataset_revision(), 'split': args.split, 'summaries': summaries, 'cases': outputs}
    if classification_manifest:
        from holdout import digest
        run['freeze_sha256'] = digest(classification_manifest)
    if 'v3' in args.modes:
        run['supplemental_sha256'] = hashlib.sha256((ROOT / 'evaluation/v3-supplemental-cases.json').read_bytes()).hexdigest()
        run['v3_settings'] = settings
    directory = ROOT / 'runs'
    directory.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = directory / f'{args.split}-{stamp}.json'
    path.write_text(json.dumps(run, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summaries, indent=2))
    print(f'Per-case results: {path}')


if __name__ == '__main__':
    main()
