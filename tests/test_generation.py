import unittest
import io
import urllib.error
import urllib.request
from unittest.mock import patch

from local_generation import LocalGenerator, NoRedirect
from pipeline import triage


class FakeGenerator:
    def __init__(self, output=None, error=None):
        self.output, self.error, self.calls = output, error, 0

    def generate(self, complaint, issuer, passage, issue):
        self.calls += 1
        if self.error:
            raise self.error
        return self.output


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.classifier = lambda text: ('card_retained', 0.7)

    def call(self, generator, issuer='other'):
        return triage('The ATM kept my card', issuer, 'v2', 'qwen35-2b',
                      classifier=self.classifier, generator=generator)

    def test_success_keeps_stored_evidence_and_source(self):
        result = self.call(FakeGenerator('Contact your card issuing bank.'))
        self.assertEqual(result['generation_status'], 'generated')
        self.assertEqual(result['passage_id'], 'atm-other')
        self.assertIn('kotak.bank.in', result['source_url'])

    def test_needs_review(self):
        result = self.call(FakeGenerator('NEEDS_REVIEW'))
        self.assertEqual(result['action'], 'review')
        self.assertEqual(result['generation_status'], 'needs_review')
        self.assertIsNone(result['draft'])

    def test_failure_or_empty_uses_curated_evidence(self):
        for generator in (FakeGenerator(error=TimeoutError()), FakeGenerator('')):
            with self.subTest(generator=generator):
                result = self.call(generator)
                self.assertEqual(result['generation_status'], 'fallback')
                self.assertEqual(result['draft'], result['evidence'])

    def test_unknown_issuer_never_calls_generator(self):
        generator = FakeGenerator('ignored')
        result = self.call(generator, 'unknown')
        self.assertEqual(result['action'], 'ask_issuer')
        self.assertEqual(generator.calls, 0)

    def test_missing_selection_uses_curated_fallback(self):
        with patch('pipeline.read_records', side_effect=lambda path: (_ for _ in ()).throw(FileNotFoundError()) if path.endswith('v2-selection.json') else __import__('starter').read_records(path)):
            result = triage('The ATM kept my card', 'other', 'v2', classifier=self.classifier)
        self.assertEqual(result['action'], 'show_guidance')
        self.assertEqual(result['generation_status'], 'fallback')
        self.assertEqual(result['draft'], result['evidence'])

    def test_remote_endpoint_rejected(self):
        with self.assertRaises(ValueError):
            LocalGenerator('qwen35-2b', 'http://example.org:8080')
        with self.assertRaises(ValueError):
            LocalGenerator('qwen35-2b', 'http://localhost:8080/proxy')

    def test_redirect_is_rejected(self):
        with self.assertRaises(urllib.error.HTTPError):
            NoRedirect().redirect_request(urllib.request.Request('http://localhost'), None, 302, '', {}, 'http://example.org')

    def test_truncated_response_is_rejected(self):
        client = LocalGenerator('qwen35-2b')
        response = io.BytesIO(b'{"model":"qwen35-2b","choices":[{"finish_reason":"length","message":{"content":"partial"}}]}')
        with patch.object(client.opener, 'open', return_value=response):
            with self.assertRaises(ValueError):
                client.generate('complaint', 'kotak', 'passage', 'card_retained')


if __name__ == '__main__':
    unittest.main()
