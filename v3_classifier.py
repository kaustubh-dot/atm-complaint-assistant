"""Load the offline V3 candidates and verify their saved calibration."""

from holdout import ROOT, digest
from starter import read_records
from zeroshot_classifier import CHECKPOINTS, HYPOTHESES, NLIClassifier

CANDIDATES = ('deberta', 'minilm', 'clef-flash')


def verify_calibration(checkpoint, calibration):
    from train import dataset_revision

    if (calibration.get('dataset_sha256') != dataset_revision()
            or calibration.get('model_id') != checkpoint.model_id
            or calibration.get('model_revision') != checkpoint.revision
            or calibration.get('hypotheses') != HYPOTHESES
            or calibration.get('supplemental_sha256') != digest(ROOT / 'evaluation/v3-supplemental-cases.json')):
        raise RuntimeError('Classification calibration does not match the dataset or model')
    expected_files = calibration.get('file_sha256', {})
    if set(expected_files) != set(checkpoint.files):
        raise RuntimeError('Classification calibration does not identify every required model file')
    for name in checkpoint.files:
        if digest(checkpoint.directory / name) != expected_files[name]:
            raise RuntimeError(f'Local model file does not match calibration: {name}')


def load_candidate(candidate):
    if candidate in CHECKPOINTS:
        checkpoint = CHECKPOINTS[candidate]
        calibration = read_records(checkpoint.calibration_path)
        verify_calibration(checkpoint, calibration)
        adapter = NLIClassifier(checkpoint.directory)
        return lambda text: adapter.predict(text, calibration['threshold']), checkpoint.revision
    if candidate == 'clef-flash':
        from clef_classifier import ClefClassifier, REVISION
        adapter = ClefClassifier()
        return adapter.predict, REVISION
    raise ValueError('Candidate does not belong to V3')
