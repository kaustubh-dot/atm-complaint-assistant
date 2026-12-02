import tempfile
import unittest
from unittest.mock import patch
from zeroshot_classifier import CHECKPOINTS, DebertaClassifier, HYPOTHESES, route_scores
from evaluate import evaluate_v3, rank_v3
from pipeline import triage
from v3_classifier import load_candidate


class ZeroShotTests(unittest.TestCase):
    def test_one_zero_and_multiple_matches(self):
        self.assertEqual(route_scores({'no_cash': .8, 'partial_cash': .2, 'card_retained': .1}, .5), 'no_cash')
        self.assertEqual(route_scores({'no_cash': .1, 'partial_cash': .2, 'card_retained': .1}, .5), 'review')
        self.assertEqual(route_scores({'no_cash': .8, 'partial_cash': .2, 'card_retained': .9}, .5), 'review')

    def test_invalid_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            route_scores({'no_cash': float('nan'), 'partial_cash': .2, 'card_retained': .1}, .5)

    def test_scores_mapped_by_hypothesis(self):
        def runner(text, hypotheses, **kwargs):
            return {'labels': hypotheses[::-1], 'scores': [.2, .3, .9]}
        label, score, scores = DebertaClassifier(runner=runner).predict('synthetic', .5)
        self.assertEqual(label, 'no_cash')
        self.assertEqual(score, .9)
        self.assertEqual(set(scores), set(HYPOTHESES))

    def test_missing_model_cache(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            DebertaClassifier(model_dir=d)

    def test_unavailable_backend_preserves_every_case(self):
        rows = [dict(id='A', text='a', label='review'), dict(id='B', text='b', label='no_cash')]
        with patch('evaluate.load_candidate', side_effect=RuntimeError('offline')):
            results, _ = evaluate_v3(rows, 'minilm')
        self.assertEqual([x['case_id'] for x in results], ['A', 'B'])
        self.assertTrue(all(x['status'] == 'unavailable' and x['prediction'] is None for x in results))
        self.assertTrue(all(x['revision'] == CHECKPOINTS['minilm'].revision for x in results))

    def test_v3_retains_shared_issuer_rules(self):
        classifier = lambda _: ('partial_cash', .8, {'partial_cash': .8})
        result = triage('a synthetic issue', 'unknown', 'v3', 'deberta', classifier=classifier)
        self.assertEqual(result['action'], 'ask_issuer')
        self.assertEqual(result['scores'], {'partial_cash': .8})

    def test_minilm_uses_its_own_calibration_and_revision(self):
        with patch('v3_classifier.read_records', return_value={'threshold': .6}) as read, \
             patch('v3_classifier.verify_calibration') as verify, \
             patch('v3_classifier.NLIClassifier') as model:
            model.return_value.predict.return_value = ('partial_cash', .8, {})
            candidate, revision = load_candidate('minilm')
            self.assertEqual(candidate('Synthetic text')[0], 'partial_cash')
            model.return_value.predict.assert_called_once_with('Synthetic text', .6)
        read.assert_called_once_with('evaluation/minilm-calibration.json')
        verify.assert_called_once_with(CHECKPOINTS['minilm'], {'threshold': .6})
        self.assertEqual(revision, CHECKPOINTS['minilm'].revision)

    def test_top_two_tied_is_reported_even_with_worse_third(self):
        def summary(f1):
            return {'status': 'ok', 'macro_f1': f1, 'recall': {'review': .8}, 'median_warm_ms': 1.0}
        data = {'v3/minilm': summary(.9), 'v3/deberta': summary(.9), 'v3/clef-flash': summary(.2)}
        ranked, tied = rank_v3(data)
        self.assertEqual(set(tied), {'minilm', 'deberta'})
        self.assertEqual(ranked[-1], 'clef-flash')


if __name__ == '__main__':
    unittest.main()
