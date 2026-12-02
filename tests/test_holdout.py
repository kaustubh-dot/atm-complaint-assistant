import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import holdout
import freeze_evaluation
import evaluate_drafting
from evaluate_drafting import preflight


class HoldoutTests(unittest.TestCase):
    def test_freeze_required_and_changed_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input.txt'
            source.write_text('original')
            freeze = root / 'freeze.json'
            with patch.object(holdout, 'ROOT', root), patch.object(holdout, 'FREEZE', freeze), patch.object(holdout, 'FILES', ('input.txt',)):
                with self.assertRaises(RuntimeError):
                    holdout.require_frozen()
                freeze.write_text(json.dumps({'reviewer': 'Test reviewer', 'review_notes': 'Synthetic test',
                    'human_review_completed': True, 'files': {'input.txt': holdout.digest(source)}}))
                self.assertEqual(holdout.require_frozen()['reviewer'], 'Test reviewer')
                source.write_text('changed')
                with self.assertRaises(RuntimeError):
                    holdout.require_frozen()

    def test_attempts_reserved_once_per_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze = root / 'freeze.json'
            freeze.write_text('synthetic freeze')
            with patch.object(holdout, 'ROOT', root), patch.object(holdout, 'FREEZE', freeze):
                holdout.reserve('drafting', ['writer-a'])
                freeze.write_text('reformatted freeze with identical configuration')
                with self.assertRaises(RuntimeError):
                    holdout.reserve('drafting', ['writer-a'])
                holdout.reserve('drafting', ['writer-b'])

    def test_reservation_rolls_back_if_later_write_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze = root / 'freeze.json'
            freeze.write_text('synthetic freeze')
            original = holdout.atomic_create_json
            calls = 0
            def fail_second(path, data):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError('injected failure')
                return original(path, data)
            with patch.object(holdout, 'ROOT', root), patch.object(holdout, 'FREEZE', freeze), \
                 patch.object(holdout, 'atomic_create_json', side_effect=fail_second):
                with self.assertRaises(OSError):
                    holdout.reserve('drafting', ['a', 'b'])
                self.assertEqual(list((root / 'runs/holdout-reservations').glob('*.json')), [])
                holdout.reserve('drafting', ['a'])

    def test_atomic_create_failure_leaves_no_partial_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'freeze.json'
            with patch('holdout.json.dump', side_effect=OSError('injected failure')):
                with self.assertRaises(OSError):
                    holdout.atomic_create_json(path, {'value': 1})
            self.assertFalse(path.exists())

    def test_drafting_preflight_requires_matching_server(self):
        props = {'model_alias': 'qwen35-2b', 'model_path': 'models/Qwen3.5-2B-Q4_K_M.gguf', 'build_info': 'expected'}
        generator = SimpleNamespace(properties=lambda: props)
        report = {'runtime_reported': {'build_info': 'expected'}}
        with patch('evaluate_drafting.read_records', return_value=report):
            preflight('qwen35-2b', generator)
            props['model_path'] = 'models/qwen2.5-1.5b-instruct-q4_k_m.gguf'
            with self.assertRaises(RuntimeError):
                preflight('qwen35-2b', generator)

    def test_human_withheld_writer_allows_classification_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'evaluation').mkdir()
            selections = {'v1': {'default': 'unigram', 'selection_status': 'selected'},
                          'v2': {'default': None, 'selection_status': 'human_reviewed', 'human_reviewer': 'Reviewer'},
                          'v3': {'default': None, 'selection_status': 'tied'}}
            for version, value in selections.items():
                (root / 'evaluation' / f'{version}-selection.json').write_text(json.dumps(value))
            target = root / 'freeze.json'
            with patch.object(freeze_evaluation, 'ROOT', root), patch.object(freeze_evaluation, 'FREEZE', target), \
                 patch.object(freeze_evaluation, 'FILES', ()), patch.object(freeze_evaluation, 'verify_writer_weights'), patch.object(freeze_evaluation, 'required_files', return_value=()), patch('draft_review.verify_review', return_value={'source_sha256': {}, '_verified_file_sha256': {}}), patch('sys.argv', ['freeze', '--reviewer', 'Reviewer', '--review-notes', 'Withheld']):
                freeze_evaluation.main()
            self.assertTrue(json.loads(target.read_text())['human_review_completed'])

    def test_withheld_writer_does_not_reserve_or_read_test_cases(self):
        args = ['evaluate_drafting', '--candidate', 'qwen35-2b', '--split', 'test']
        with patch('sys.argv', args), patch('holdout.require_frozen'), patch('holdout.reserve') as reserve, \
             patch('evaluate_drafting.read_records', return_value={'default': None}) as read, \
             self.assertRaises(SystemExit):
            evaluate_drafting.main()
        reserve.assert_not_called()
        read.assert_called_once_with('evaluation/v2-selection.json')

    def test_tied_writer_does_not_reserve_or_read_test_cases(self):
        args = ['evaluate_drafting', '--candidate', 'qwen35-2b', '--split', 'test']
        selection = {'default': None, 'tied_candidates': ['qwen35-2b', 'qwen25-1.5b']}
        with patch('sys.argv', args), patch('holdout.require_frozen'), patch('holdout.reserve') as reserve, \
             patch('evaluate_drafting.read_records', return_value=selection) as read, \
             patch('sys.stderr') as stderr, self.assertRaises(SystemExit):
            evaluate_drafting.main()
        reserve.assert_not_called()
        read.assert_called_once_with('evaluation/v2-selection.json')
        self.assertIn('selection is tied', ''.join(call.args[0] for call in stderr.write.call_args_list))


if __name__ == '__main__':
    unittest.main()
