import copy
import unittest

from prepare_data import load, make_splits, validate_examples, validate_splits


class DataTests(unittest.TestCase):
    def setUp(self):
        self.rows = load('data/examples.json')
        self.fixtures = load('evaluation/cases.json')
        self.splits = load('data/splits.json')

    def test_existing_data_and_splits(self):
        self.assertEqual(validate_examples(self.rows, self.fixtures), [])
        self.assertEqual(validate_splits(self.rows, self.splits), [])
        self.assertEqual(self.splits, make_splits(self.rows))
        self.assertEqual(self.splits['S07'], 'demo_only')
        self.assertEqual(self.splits['REVIEW-DUAL-03'], 'test')
        self.assertTrue(any(self.splits[f'REVIEW-DUAL-{i:02d}'] == 'validation' for i in range(1, 7)))

    def test_duplicate_id_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows.append(copy.deepcopy(rows[0]))
        self.assertTrue(any('Duplicate ID' in e for e in validate_examples(rows, self.fixtures)))

    def test_family_leakage_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        row = copy.deepcopy(next(r for r in rows if self.splits[r['id']] == 'train'))
        row['id'] = 'injected'
        rows.append(row)
        splits = dict(self.splits, injected='test')
        self.assertTrue(any('Family leakage' in e for e in validate_splits(rows, splits)))

    def test_conflicting_normalized_duplicate_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        row = copy.deepcopy(rows[0])
        row.update(id='injected', text='  ' + row['text'].upper() + '  ', label='review')
        rows.append(row)
        self.assertTrue(any('Conflicting duplicate' in e for e in validate_examples(rows, self.fixtures)))

    def test_duplicate_text_cannot_cross_families_or_splits(self):
        rows = copy.deepcopy(self.rows)
        row = copy.deepcopy(next(r for r in rows if self.splits[r['id']] == 'train'))
        row.update(id='injected', family='different', text=' ' + row['text'].upper() + ' ')
        rows.append(row)
        self.assertTrue(any('multiple families' in e for e in validate_examples(rows, self.fixtures)))
        self.assertTrue(any('Duplicate text across splits' in e for e in validate_splits(rows, dict(self.splits, injected='test'))))

    def test_invalid_types_are_reported(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['id'] = []
        rows[1]['family'] = {}
        rows[2]['label'] = []
        self.assertGreaterEqual(len(validate_examples(rows, self.fixtures)), 3)
        splits = dict(self.splits, S01=[])
        self.assertTrue(any('Invalid split' in e for e in validate_splits(self.rows, splits)))

    def test_three_families_cover_each_split(self):
        rows = [dict(id=f'{label}-{i}', family=f'{label}-{i}', label=label, text=f'{label} scenario {i}', origin='generated', demo_only=False)
                for label in ('no_cash', 'partial_cash', 'card_retained', 'review') for i in range(3)]
        self.assertEqual(validate_splits(rows, make_splits(rows)), [])

    def test_mixed_family_can_repair_missing_coverage(self):
        labels = ('no_cash', 'partial_cash', 'card_retained', 'review')
        rows = [dict(id=f'{label}-{i}', family=f'{label}-{i}', label=label, text=f'{label}-{i}', origin='generated', demo_only=False)
                for label in labels for i in range(2)]
        rows += [dict(id=f'mixed-{label}', family='mixed', label=label, text=f'mixed-{label}', origin='generated', demo_only=False)
                 for label in labels]
        self.assertEqual(validate_splits(rows, make_splits(rows)), [])


if __name__ == '__main__':
    unittest.main()
