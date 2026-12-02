"""Optional TypeSafe Jev Choice adapter for explicitly synthetic inputs."""
import os
from choice_classifier import CRITERIA, INSTRUCTIONS, validate_choice

MODEL = 'jev-1.14.0'


class JevClassifier:
    def __init__(self, client_factory=None, choice_factory=None):
        self.client_factory = client_factory
        self.choice_factory = choice_factory
        self.revision = MODEL

    def predict(self, text, *, synthetic=False):
        if not synthetic:
            raise ValueError('Hosted Jev accepts explicitly synthetic inputs only')
        if not os.environ.get('TYPESAFE_API_KEY') and self.client_factory is None:
            raise RuntimeError('TYPESAFE_API_KEY is not configured')
        if self.client_factory is None:
            from typesafe_sdk import Choice, TypeSafeClient
            self.client_factory, self.choice_factory = TypeSafeClient, Choice
        question = self.choice_factory(instructions=INSTRUCTIONS, criteria=CRITERIA)
        with self.client_factory(model=MODEL) as client:
            response = client.system_one(state=text, questions={'issue': question})
        answer = response.choices['issue']
        self.revision = getattr(response, 'model', None) or MODEL
        return validate_choice(getattr(answer, 'choice', None), getattr(answer, 'probabilities', None))
