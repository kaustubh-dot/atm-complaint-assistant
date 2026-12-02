"""Load and apply persisted classical classifiers."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
CANDIDATES = ('unigram', 'unigram-bigram')


def load_model(candidate):
    if candidate not in CANDIDATES:
        raise ValueError(f'Unknown V1 candidate: {candidate}')
    return joblib.load(ROOT / 'models' / f'v1-{candidate}.joblib')


def predict(model, text):
    label = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    return label, float(max(probabilities))
