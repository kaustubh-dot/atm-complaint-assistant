import unittest
from unittest.mock import patch

from pipeline import triage
from starter import read_records


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.guidance = read_records('data/guidance.json')
        self.url = 'https://www.kotak.bank.in/en/customer-service/grievance-redressal/atm-services.html'
        self.force = lambda text: ('partial_cash', 0.75)

    def test_same_complaint_uses_issuer_specific_evidence(self):
        for issuer, passage in [('kotak', 'atm-kotak'), ('other', 'atm-other')]:
            with self.subTest(issuer=issuer):
                result = triage('I received some cash', issuer, 'v1', 'unigram', guidance=self.guidance, classifier=self.force)
                self.assertEqual(result['label'], 'partial_cash')
                self.assertEqual(result['passage_id'], passage)
                self.assertEqual(result['source_url'], self.url)
                self.assertEqual(result['evidence'], next(x['text'] for x in self.guidance if x['id'] == passage))

    def test_unknown_issuer_and_missing_evidence(self):
        result = triage('some cash', 'unknown', classifier=self.force, guidance=self.guidance)
        self.assertEqual(result['action'], 'ask_issuer')
        self.assertIsNone(result['source_url'])
        result = triage('some cash', 'kotak', classifier=self.force, guidance=[])
        self.assertEqual(result['action'], 'review')
        self.assertIsNone(result['passage_id'])

    def test_missing_corpus_requires_review(self):
        with patch('pipeline.read_records', side_effect=FileNotFoundError('missing corpus')):
            result = triage('some cash', 'kotak', classifier=self.force)
        self.assertEqual(result['action'], 'review')
        self.assertIsNone(result['source_url'])

    def test_url_is_taken_from_selected_record(self):
        guidance = [dict(id='a', issuer='kotak', text='one', url='https://example.org/one'),
                    dict(id='b', issuer='other', text='two', url='https://example.org/two')]
        result = triage('some cash', 'other', classifier=self.force, guidance=guidance)
        self.assertEqual(result['passage_id'], 'b')
        self.assertEqual(result['source_url'], 'https://example.org/two')

    def test_review_precedes_issuer_and_empty_precedes_classifier(self):
        result = triage('something', 'unknown', classifier=lambda _: ('review', None))
        self.assertEqual(result['action'], 'review')
        def fail(_):
            raise AssertionError('classifier must not be called')
        result = triage('   ', 'other', classifier=fail)
        self.assertEqual(result['action'], 'ask_description')

    def test_classifier_failure_is_unavailable(self):
        def fail(_):
            raise RuntimeError('backend down')
        result = triage('some cash', 'kotak', classifier=fail)
        self.assertEqual(result['action'], 'unavailable')
        self.assertIsNone(result['label'])
        self.assertIsNone(result['passage_id'])

    def test_unavailable_default_retains_candidate(self):
        with patch('pipeline.read_records', return_value={'default': 'unigram-bigram'}), \
                patch('pipeline._v1_classifier', side_effect=RuntimeError('unavailable')):
            result = triage('a complaint', 'kotak', mode='v1')
        self.assertEqual(result['action'], 'unavailable')
        self.assertEqual(result['candidate'], 'unigram-bigram')


if __name__ == '__main__':
    unittest.main()
