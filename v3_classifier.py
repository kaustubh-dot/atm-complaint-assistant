"""Lazy V3 candidate loading, with unavailable backends surfaced to callers."""
import hashlib
from pathlib import Path

from starter import read_records

CANDIDATES = ('jev', 'deberta', 'clef-flash')


def verify_deberta(calibration):
    from train import dataset_revision
    from zeroshot_classifier import MODEL_DIR, REVISION
    supplemental_path = MODEL_DIR.parent.parent / 'evaluation' / 'v3-supplemental-cases.json'
    supplemental_hash = hashlib.sha256(supplemental_path.read_bytes()).hexdigest()
    if (calibration['dataset_sha256'] != dataset_revision() or calibration['model_revision'] != REVISION
            or calibration.get('supplemental_sha256') != supplemental_hash):
        raise RuntimeError('DeBERTa calibration does not match the dataset or model revision')
    for name, expected in calibration['file_sha256'].items():
        h = hashlib.sha256()
        with (MODEL_DIR / name).open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise RuntimeError(f'DeBERTa cache file does not match calibration: {name}')


def load_candidate(candidate, *, synthetic=False):
    if candidate == 'deberta':
        from zeroshot_classifier import DebertaClassifier, REVISION
        calibration = read_records('evaluation/deberta-calibration.json')
        verify_deberta(calibration)
        adapter = DebertaClassifier()
        return lambda text: adapter.predict(text, calibration['threshold']), REVISION
    if candidate == 'jev':
        import os
        if not synthetic:
            raise RuntimeError('Jev requires explicit synthetic-input confirmation')
        if not os.environ.get('TYPESAFE_API_KEY'):
            raise RuntimeError('TYPESAFE_API_KEY is not configured')
        from jev_classifier import JevClassifier, MODEL
        adapter = JevClassifier()
        def call(text):
            result = adapter.predict(text, synthetic=True)
            call.revision = adapter.revision
            return result
        call.revision = MODEL
        return call, MODEL
    if candidate == 'clef-flash':
        from clef_classifier import ClefClassifier, REVISION
        adapter = ClefClassifier()
        return adapter.predict, REVISION
    raise ValueError('Candidate does not belong to V3')
