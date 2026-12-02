import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Streamlit is optional')
class ReviewScreenTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cases = [{'id': f'DV{i:02d}', 'issuer': 'other', 'expected_outcome': 'draft'} for i in range(1, 7)]
        candidates = ('qwen35-2b', 'qwen25-1.5b')
        self.runs = {candidate: {'cases': [
            {'case_id': case['id'], 'complaint': 'Synthetic complaint', 'evidence': 'Contact the issuing bank.',
             'source_url': 'https://example.org', 'required_action': 'Contact the issuer.',
             'unsupported_claim_to_watch': 'Any promise.', 'status': 'generated', 'draft': 'Contact the issuing bank.'}
            for case in self.cases]} for candidate in candidates}
        self.files = {'evaluation/drafting-validation/qwen35-2b.json': 'original'}
        self.loader = patch('draft_review.load_validation', return_value=(self.cases, self.runs, self.files))
        self.root_patch = patch('draft_review.ROOT', self.root)
        self.save = patch('draft_review.save_review', return_value=({}, {'default': 'qwen35-2b', 'tied_candidates': [], 'selection_provisional': False}))
        self.loader.start(); self.root_patch.start(); self.save_mock = self.save.start()
        self.addCleanup(self.loader.stop); self.addCleanup(self.root_patch.stop); self.addCleanup(self.save.stop)
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'review_drafts_app.py')).run()

    def test_screen_loads_all_cases_without_creating_review(self):
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.expander), 6)
        self.assertEqual(len(self.app.radio), 36)
        self.assertTrue(all(widget.value is None for widget in self.app.radio))
        self.app.button[0].click().run()
        self.save_mock.assert_not_called()
        self.assertTrue(any('personally reviewed' in x.value for x in self.app.error))

    def test_complete_form_passes_only_explicit_judgments_to_save(self):
        self.app.text_input[0].set_value('Test reviewer')
        self.app.text_area[0].set_value('Synthetic UI test only')
        for radio in self.app.radio:
            radio.set_value('incorrect' if radio.label == 'Was the draft or deferral correct?' else 'no')
        for text in self.app.text_area[1:]:
            text.set_value('Synthetic review note')
        self.app.checkbox[0].check()
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.success)
        self.assertEqual(self.save_mock.call_args.args[0], 'Test reviewer')
        self.assertEqual(len(self.save_mock.call_args.args[1]), 2)
        self.assertEqual(self.save_mock.call_args.args[2], 'Synthetic UI test only')
        self.assertTrue(self.save_mock.call_args.kwargs['expected_sources'])

    def test_changed_records_stop_a_stale_review(self):
        changed = dict(self.files, **{'evaluation/drafting-validation/qwen35-2b.json': 'changed'})
        self.loader.stop()
        with patch('draft_review.load_validation', return_value=(self.cases, self.runs, changed)):
            self.app.run()
        self.save_mock.assert_not_called()
        self.assertTrue(any('records changed' in x.value.lower() for x in self.app.error))


if __name__ == '__main__':
    unittest.main()
