import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classifier import predict
from evaluate import evaluate, report
from train import train_candidate


class ClassifierTests(unittest.TestCase):
    def test_saved_pipeline_reproduces_in_memory_prediction(self):
        model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
                          ('classifier', LogisticRegression(random_state=42))])
        model.fit(['no cash came out', 'some money came out', 'card remained inside', 'unclear problem'],
                  ['no_cash', 'partial_cash', 'card_retained', 'review'])
        expected = predict(model, 'card remained inside')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(model, path)
            actual = predict(joblib.load(path), 'card remained inside')
        self.assertEqual(expected, actual)

    def test_unavailable_prediction_counts_as_miss(self):
        records = [dict(gold='no_cash', prediction=None), dict(gold='review', prediction='review')]
        result = report(records)
        self.assertEqual(result['failures'], 1)
        self.assertEqual(result['recall']['no_cash'], 0)
        self.assertEqual(result['recall']['review'], 1)
        self.assertEqual(result['confusion_matrix'][0][-1], 1)

    def test_unavailable_model_preserves_each_case(self):
        rows = [dict(id='A', text='one', label='review'), dict(id='B', text='two', label='no_cash')]
        with patch('evaluate.load_model', side_effect=FileNotFoundError('model missing')):
            records, _ = evaluate(rows, 'v1', 'unigram')
        self.assertEqual([r['case_id'] for r in records], ['A', 'B'])
        self.assertTrue(all(r['status'] == 'unavailable' and r['prediction'] is None for r in records))

    def test_wrong_mode_candidate_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([], 'v0', 'unigram')

    def test_manifest_mismatch_does_not_run_model(self):
        rows = [dict(id='A', text='one', label='review')]
        with patch('evaluate.ROOT') as root, patch('evaluate.load_model') as loader:
            root.__truediv__.return_value.__truediv__.return_value.read_bytes.return_value = b'wrong model'
            records, _ = evaluate(rows, 'v1', 'unigram', expected_revision='expected')
        loader.assert_not_called()
        self.assertEqual(records[0]['status'], 'unavailable')

    def test_one_validation_failure_is_a_miss_not_an_unavailable_candidate(self):
        labels = ['no_cash', 'partial_cash', 'card_retained', 'review']
        texts = ['no money dispensed', 'part of money dispensed', 'card trapped inside', 'unclear general request']
        train_rows = [dict(text=t, label=l) for t, l in zip(texts, labels)]
        def sometimes_fails(model, text):
            if text == texts[0]:
                raise RuntimeError('injected failure')
            return predict(model, text)

        with tempfile.TemporaryDirectory() as directory, patch('train.predict', side_effect=sometimes_fails):
            result = train_candidate('unigram', train_rows, train_rows, labels, Path(directory))
        self.assertEqual(result['status'], 'partial_failure')
        self.assertEqual(result['failures'], 1)
        self.assertEqual(result['cases'], 4)


if __name__ == '__main__':
    unittest.main()
