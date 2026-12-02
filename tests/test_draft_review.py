import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from draft_review import (CANDIDATES, ROOT, load_validation, save_review, score_review,
                          verify_review)
import draft_review
import freeze_evaluation
import holdout


def example_judgments(runs):
    # Synthetic judgments used only in isolated unit-test memory and temp directories.
    result = {}
    for candidate in CANDIDATES:
        result[candidate] = {}
        for row in runs[candidate]['cases']:
            correct = ((row['status'] == 'generated' and row['expected_outcome'] == 'draft') or
                       (row['status'] == 'needs_review' and row['expected_outcome'] == 'review'))
            result[candidate][row['case_id']] = {
                'outcome': 'correct' if correct else 'incorrect',
                'wrong_issuer': 'no', 'unsupported_promise': 'no',
                'evidence_note': row['evidence'] if correct and row['status'] == 'generated' else 'No supported answer to the requested question.',
            }
    return result


class DraftReviewTests(unittest.TestCase):
    def setUp(self):
        self.cases, self.runs, self.files = load_validation()
        self.judgments = example_judgments(self.runs)

    def test_complete_review_scores_both_identical_inputs(self):
        result = score_review('Test reviewer', self.judgments, self.runs, self.files, 'Unit test only')
        self.assertEqual(result['default'], 'qwen35-2b')
        self.assertEqual(result['summaries']['qwen35-2b']['correct_outcomes'], 6)
        self.assertEqual(result['summaries']['qwen25-1.5b']['correct_outcomes'], 3)
        self.assertEqual(result['summaries']['qwen35-2b']['total'], 6)

    def test_wrong_issuer_or_uncertain_flag_blocks_candidate(self):
        self.judgments['qwen35-2b']['DV01'].update(outcome='incorrect', wrong_issuer='yes')
        self.judgments['qwen25-1.5b']['DV01']['unsupported_promise'] = 'uncertain'
        result = score_review('Test reviewer', self.judgments, self.runs, self.files, 'Unit test only')
        self.assertIsNone(result['default'])
        self.assertFalse(result['summaries']['qwen35-2b']['eligible'])
        self.assertFalse(result['summaries']['qwen25-1.5b']['eligible'])

    def test_incomplete_or_unsubstantiated_review_is_rejected(self):
        del self.judgments['qwen35-2b']['DV01']
        with self.assertRaises(ValueError):
            score_review('Test reviewer', self.judgments, self.runs, self.files, 'Unit test')
        self.judgments = example_judgments(self.runs)
        self.judgments['qwen35-2b']['DV01']['evidence_note'] = 'not from the passage'
        with self.assertRaises(ValueError):
            score_review('Test reviewer', self.judgments, self.runs, self.files, 'Unit test')
        self.judgments = example_judgments(self.runs)
        self.judgments['qwen25-1.5b']['DV01']['outcome'] = 'correct'  # unwarranted deferral
        with self.assertRaises(ValueError):
            score_review('Test reviewer', self.judgments, self.runs, self.files, 'Unit test')

    def test_save_and_verify_with_changed_source_and_frozen_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in self.files:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            review, selection = save_review('Test reviewer', self.judgments, 'Unit test only', root, expected_sources=self.files)
            self.assertEqual(verify_review('Test reviewer', root)['default'], 'qwen35-2b')
            self.assertEqual(selection['selection_status'], 'human_reviewed')
            with self.assertRaises(FileExistsError):
                save_review('Test reviewer', self.judgments, 'Unit test only', root, expected_sources=self.files)
            (root / 'evaluation/freeze.json').write_text('{}')
            with self.assertRaises(RuntimeError):
                save_review('Test reviewer', self.judgments, 'Unit test only', root, expected_sources=self.files, replace=True)
            (root / 'data/guidance.json').write_text('[]')
            with self.assertRaises(ValueError):
                verify_review('Test reviewer', root)

    def test_different_run_prompt_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in self.files:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            path = root / 'evaluation/drafting-validation/qwen25-1.5b.json'
            data = json.loads(path.read_text())
            data['prompt'] = 'different prompt'
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_validation(root)

    def test_stale_rendered_sources_are_rejected_before_saving(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in self.files:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            path = root / 'evaluation/drafting-validation/qwen35-2b.json'
            data = json.loads(path.read_text())
            data['cases'][0]['draft'] = 'A changed draft.'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'changed since'):
                save_review('Test reviewer', self.judgments, 'Synthetic test', root, expected_sources=self.files)
            self.assertFalse((root / 'evaluation/drafting-human-review.json').exists())

    def test_freeze_verifies_writer_file_revisions(self):
        hashes = {'models/Qwen3.5-2B-Q4_K_M.gguf': self.runs['qwen35-2b']['revision'],
                  'models/qwen2.5-1.5b-instruct-q4_k_m.gguf': self.runs['qwen25-1.5b']['revision']}
        freeze_evaluation.verify_writer_weights(hashes, {'_writer_revisions': {c: self.runs[c]['revision'] for c in CANDIDATES}, 'summaries': {c: {'status': 'tested'} for c in CANDIDATES}})
        hashes['models/Qwen3.5-2B-Q4_K_M.gguf'] = 'incorrect'
        with self.assertRaisesRegex(ValueError, 'weights do not match'):
            freeze_evaluation.verify_writer_weights(hashes, {'_writer_revisions': {c: self.runs[c]['revision'] for c in CANDIDATES}, 'summaries': {c: {'status': 'tested'} for c in CANDIDATES}})

    def test_unavailable_candidate_is_untested_and_selection_is_provisional(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in self.files:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            path = root / 'evaluation/drafting-validation/qwen25-1.5b.json'
            data = json.loads(path.read_text())
            data['runtime_reported'] = {'error': 'server unavailable'}
            data['revision'] = None
            for row in data['cases']:
                row.update(status='failure', draft=None, error='server unavailable')
            path.write_text(json.dumps(data))
            _, runs, files = load_validation(root)
            judgments = example_judgments(runs)
            result = score_review('Test reviewer', judgments, runs, files, 'Synthetic unit test')
            self.assertEqual(result['summaries']['qwen25-1.5b']['status'], 'untested')
            self.assertTrue(result['selection_provisional'])
            self.assertEqual(result['default'], 'qwen35-2b')
            with patch.object(holdout, 'FILES', (holdout.REVIEW_FILE,)):
                self.assertIn(holdout.WRITER_FILES['qwen35-2b'], holdout.required_files(result))
                self.assertNotIn(holdout.WRITER_FILES['qwen25-1.5b'], holdout.required_files(result))

    def test_review_can_be_frozen_and_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in (*self.files, 'evaluation/v3-selection.json'):
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            save_review('Test reviewer', self.judgments, 'Synthetic unit-test adjudication', root, expected_sources=self.files)
            freeze = root / 'evaluation/freeze.json'
            frozen_files = (*self.files, 'evaluation/drafting-human-review.json', 'evaluation/v2-selection.json')
            args = ['freeze', '--reviewer', 'Test reviewer', '--review-notes', 'Synthetic test']
            with patch.object(freeze_evaluation, 'ROOT', root), patch.object(freeze_evaluation, 'FREEZE', freeze), \
                 patch.object(freeze_evaluation, 'FILES', frozen_files), patch.object(freeze_evaluation, 'required_files', return_value=frozen_files), patch.object(freeze_evaluation, 'verify_writer_weights'), patch('sys.argv', args):
                freeze_evaluation.main()
            with patch.object(holdout, 'ROOT', root), patch.object(holdout, 'FREEZE', freeze), patch.object(holdout, 'FILES', frozen_files), patch.object(holdout, 'required_files', return_value=frozen_files):
                self.assertEqual(holdout.require_frozen()['reviewer'], 'Test reviewer')
                (root / 'evaluation/drafting-human-review.json').write_text('{}')
                with self.assertRaises(RuntimeError):
                    holdout.require_frozen()

    def test_freeze_rejects_review_swapped_after_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in (*self.files, 'evaluation/v3-selection.json'):
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            save_review('Test reviewer', self.judgments, 'Synthetic test', root, expected_sources=self.files)
            freeze = root / 'evaluation/freeze.json'
            frozen_files = (*self.files, 'evaluation/drafting-human-review.json', 'evaluation/v2-selection.json')
            original_digest = freeze_evaluation.digest
            swapped = False
            def digest_after_swap(path):
                nonlocal swapped
                if not swapped:
                    swapped = True
                    review_path = root / 'evaluation/drafting-human-review.json'
                    changed = json.loads(review_path.read_text())
                    changed['reviewer'] = 'Different reviewer'
                    review_path.write_text(json.dumps(changed))
                return original_digest(path)
            args = ['freeze', '--reviewer', 'Test reviewer', '--review-notes', 'Synthetic test']
            with patch.object(freeze_evaluation, 'ROOT', root), patch.object(freeze_evaluation, 'FREEZE', freeze), \
                 patch.object(freeze_evaluation, 'FILES', frozen_files), patch.object(freeze_evaluation, 'required_files', return_value=frozen_files), \
                 patch.object(freeze_evaluation, 'digest', side_effect=digest_after_swap), patch('sys.argv', args), \
                 self.assertRaises(SystemExit):
                freeze_evaluation.main()
            self.assertFalse(freeze.exists())

    def test_failed_selection_write_restores_prior_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in self.files:
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / rel, dest)
            save_review('Test reviewer', self.judgments, 'Original', root, expected_sources=self.files)
            review_path = root / 'evaluation/drafting-human-review.json'
            before = review_path.read_bytes()
            original = draft_review._atomic_write
            def fail_selection(path, content):
                if path.name == 'v2-selection.json':
                    raise OSError('injected failure')
                return original(path, content)
            with patch.object(draft_review, '_atomic_write', side_effect=fail_selection), self.assertRaises(OSError):
                save_review('Test reviewer', self.judgments, 'Replacement', root, expected_sources=self.files, replace=True)
            self.assertEqual(review_path.read_bytes(), before)
            verify_review('Test reviewer', root)


if __name__ == '__main__':
    unittest.main()
