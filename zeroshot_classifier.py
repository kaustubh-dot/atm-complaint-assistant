"""Offline three-hypothesis DeBERTa classifier with a validation-tuned threshold."""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'MoritzLaurer/deberta-v3-base-zeroshot-v2.0'
REVISION = '8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8'
MODEL_DIR = ROOT / 'models' / 'deberta'
HYPOTHESES = {
    'no_cash': 'The ATM dispensed no cash for the withdrawal.',
    'partial_cash': 'The ATM dispensed some but less than the requested cash.',
    'card_retained': 'The ATM kept the customer’s card.',
}


def route_scores(scores, threshold):
    if set(scores) != set(HYPOTHESES) or not 0 <= threshold <= 1:
        raise ValueError('Invalid issue scores or threshold')
    if any(not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores.values()):
        raise ValueError('Invalid issue score')
    matches = [label for label, score in scores.items() if score >= threshold]
    return matches[0] if len(matches) == 1 else 'review'


class DebertaClassifier:
    def __init__(self, model_dir=MODEL_DIR, runner=None):
        if runner is not None:
            self.runner = runner
            return
        path = Path(model_dir)
        if not (path / 'config.json').is_file() or not (path / 'model.safetensors').is_file():
            raise FileNotFoundError(f'DeBERTa model cache missing: {path}')
        import torch
        from transformers import pipeline
        torch.set_num_threads(4)
        self.runner = pipeline('zero-shot-classification', model=str(path), tokenizer=str(path),
                               device=-1, model_kwargs={'local_files_only': True})

    def scores(self, text):
        output = self.runner(text, list(HYPOTHESES.values()), hypothesis_template='{}', multi_label=True)
        values = dict(zip(output['labels'], output['scores']))
        if set(values) != set(HYPOTHESES.values()):
            raise ValueError('Invalid zero-shot model output')
        scores = {label: float(values[hypothesis]) for label, hypothesis in HYPOTHESES.items()}
        route_scores(scores, .5)  # validate scores independently of the chosen threshold
        return scores

    def predict(self, text, threshold):
        scores = self.scores(text)
        return route_scores(scores, threshold), max(scores.values()), scores
