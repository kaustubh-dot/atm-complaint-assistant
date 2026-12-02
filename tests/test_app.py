import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Streamlit is optional')
class AppTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run()

    def test_missing_description(self):
        self.app.button[0].click().run()
        self.assertIn('Describe the ATM problem.', [x.value for x in self.app.warning])
        self.assertFalse(self.app.exception)

    def test_issuer_update_preserves_complaint_and_changes_evidence(self):
        app = self.app
        app.text_area[0].set_value('The ATM kept my card').run()
        app.button[0].click().run()
        self.assertIn('Which bank issued your card?', [x.value for x in app.info])
        app.selectbox[2].select('Another bank').run()
        self.assertEqual(app.text_area[0].value, 'The ATM kept my card')
        app.button[0].click().run()
        self.assertIn('Passage: atm-other', [x.value for x in app.caption])
        app.selectbox[2].select('Card issuer at kotak.com').run()
        app.button[0].click().run()
        self.assertIn('Passage: atm-kotak', [x.value for x in app.caption])
        self.assertFalse(app.exception)

    def test_ambiguous_case_review(self):
        app = self.app
        app.text_area[0].set_value('My account was debited').run()
        app.button[0].click().run()
        self.assertIn('Send this case for manual review.', [x.value for x in app.warning])

    def test_unavailable_classifier_exposes_fallback_choice(self):
        app = self.app
        app.selectbox[0].select('V3 · Zero-shot classifier').run()
        app.selectbox[1].select('clef-flash').run()
        app.text_area[0].set_value('The ATM kept my card').run()
        with patch('v3_classifier.load_candidate', side_effect=FileNotFoundError('checkpoint missing')):
            app.button[0].click().run()
        self.assertTrue(app.error)
        self.assertTrue(any('V0 baseline' in x.value for x in app.info))
        self.assertFalse(app.exception)

    def test_missing_evidence_goes_to_review(self):
        app = self.app
        app.text_area[0].set_value('The ATM kept my card').run()
        app.selectbox[2].select('Card issuer at kotak.com').run()
        with patch('pipeline.read_records', return_value=[]):
            app.button[0].click().run()
        self.assertIn('Applicable guidance is missing. Request review.', [x.value for x in app.warning])

    def test_local_failure_shows_curated_fallback(self):
        app = self.app
        app.selectbox[0].select('V2 · Local drafting').run()
        app.text_area[0].set_value('Synthetic ATM issue').run()
        app.selectbox[2].select('Another bank').run()
        with patch('pipeline._v1_classifier', return_value=('unigram-bigram', lambda _: ('card_retained', .7))), \
             patch('local_generation.LocalGenerator.generate', side_effect=TimeoutError('offline')):
            app.button[0].click().run()
        self.assertIn('Response path: curated fallback', [x.value for x in app.caption])
        self.assertIn('Contact the bank that issued your card', app.text_area[1].value)

    def test_edit_survives_hiding_and_restoring_result(self):
        app = self.app
        app.text_area[0].set_value('The ATM kept my card').run()
        app.selectbox[2].select('Card issuer at kotak.com').run()
        app.button[0].click().run()
        app.text_area[1].set_value('My edited synthetic reply').run()
        app.selectbox[2].select('Another bank').run()
        app.selectbox[2].select('Card issuer at kotak.com').run()
        self.assertEqual(app.text_area[1].value, 'My edited synthetic reply')

    def test_minilm_runs_without_a_credential_prompt(self):
        app = self.app
        app.selectbox[0].select('V3 · Zero-shot classifier').run()
        app.selectbox[1].select('minilm').run()
        app.text_area[0].set_value('The ATM kept my card').run()
        with patch('v3_classifier.load_candidate', return_value=(lambda _: ('card_retained', .9), 'mini-rev')) as load:
            app.button[0].click().run()
        load.assert_called_once_with('minilm')
        self.assertIn('Which bank issued your card?', [x.value for x in app.info])

    def test_no_manifest_default_requires_explicit_candidate(self):
        import starter
        original = starter.read_records
        def read(path):
            return {'default': None} if path == 'evaluation/v1-selection.json' else original(path)
        with patch('starter.read_records', side_effect=read):
            self.app.selectbox[0].select('V1 · Trained classifier').run()
        self.assertIsNone(self.app.selectbox[1].value)
        self.assertTrue(self.app.button[0].disabled)


if __name__ == '__main__':
    unittest.main()
