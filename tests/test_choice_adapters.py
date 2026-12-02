import unittest
import tempfile
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from choice_classifier import CRITERIA
from clef_classifier import ClefClassifier, load_model_module, verify_cache, MODEL_ID, REVISION
from jev_classifier import JevClassifier


class FakeClient:
    def __init__(self, model):
        self.model = model
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def system_one(self, state, questions):
        return SimpleNamespace(model='jev-test', choices={'issue': SimpleNamespace(choice='review', probabilities={k: .25 for k in CRITERIA})})


class ChoiceAdapterTests(unittest.TestCase):
    def test_jev_valid_and_hosted_gate(self):
        adapter = JevClassifier(FakeClient, lambda **kwargs: kwargs)
        with self.assertRaises(ValueError):
            adapter.predict('not marked synthetic')
        label, score, probs = adapter.predict('synthetic', synthetic=True)
        self.assertEqual((label, score, adapter.revision), ('review', .25, 'jev-test'))
        self.assertEqual(set(probs), set(CRITERIA))

    def test_jev_missing_key(self):
        with patch.dict('os.environ', {}, clear=True), self.assertRaises(RuntimeError):
            JevClassifier().predict('synthetic', synthetic=True)

    def test_clef_valid_and_invalid_output(self):
        good = {'answers': {'issue': {'choice': 'card_retained', 'probabilities': {k: .25 for k in CRITERIA}}}}
        label, score, _ = ClefClassifier(runner=lambda _: good).predict('synthetic')
        self.assertEqual((label, score), ('card_retained', .25))
        bad = {'answers': {'issue': {'choice': 'unknown'}}}
        with self.assertRaises(ValueError):
            ClefClassifier(runner=lambda _: bad).predict('synthetic')

    def test_clef_missing_cache(self):
        with self.assertRaises(FileNotFoundError):
            ClefClassifier(model_dir='/nonexistent-clef-cache')

    def test_clef_module_supports_postponed_dataclass_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'joint_schema_model.py'
            path.write_text('from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\nclass Row:\n    value: int\n')
            module = load_model_module(path)
            self.assertEqual(module.Row(3).value, 3)

    def test_clef_cache_checks_expected_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'file').write_bytes(b'original')
            manifest = path / 'manifest.json'
            manifest.write_text(json.dumps({'model': MODEL_ID, 'revision': REVISION,
                'sha256': {'file': hashlib.sha256(b'original').hexdigest()}}))
            verify_cache(path, manifest)
            (path / 'file').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_cache(path, manifest)
