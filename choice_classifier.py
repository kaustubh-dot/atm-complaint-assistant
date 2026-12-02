"""Shared canonical issue choices for optional classification adapters."""
import math

CRITERIA = {
    'no_cash': 'No cash was dispensed during an ATM withdrawal.',
    'partial_cash': 'Some cash was dispensed but less than the requested withdrawal.',
    'card_retained': 'The ATM kept the card.',
    'review': 'The outcome is unclear, unrelated, unsupported, or describes multiple issues.',
}
INSTRUCTIONS = 'Choose the single ATM issue; use review for multiple or unclear issues.'


def validate_choice(choice, probabilities):
    if choice not in CRITERIA:
        raise ValueError('Classifier returned an invalid or missing choice')
    if probabilities is None:
        return choice, None, None
    if not isinstance(probabilities, dict) or set(probabilities) != set(CRITERIA):
        raise ValueError('Classifier returned invalid choice probabilities')
    scores = {k: float(v) for k, v in probabilities.items()}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError('Classifier returned invalid choice probabilities')
    return choice, scores[choice], scores
