import unittest

from pipeline import triage
from retrieval import PORTFOLIO_CORPUS, retrieve, retrieve_ranked
from starter import read_records


class RankedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.corpus = read_records(PORTFOLIO_CORPUS)

    def test_ranked_lookup_selects_identifier_for_each_issuer(self):
        question = 'The ATM gave me no cash. Which terminal identifier should I include?'
        for issuer in ('kotak', 'other'):
            with self.subTest(issuer=issuer):
                self.assertEqual(retrieve(issuer, self.corpus)['id'], f'atm-{issuer}')
                self.assertEqual(retrieve_ranked(issuer, self.corpus, question)['id'], f'atm-{issuer}-id')

    def test_unsupported_refund_timing_returns_review_without_generation(self):
        def no_writer_call(*args, **kwargs):
            self.fail('Writer should be skipped when there is no applicable passage')
        class Writer:
            generate = staticmethod(no_writer_call)
        result = triage('I got no cash. How long until I get my money back?', 'other',
                        'v3', 'deberta', classifier=lambda _: ('no_cash', .9),
                        retrieval='ranked', generator=Writer())
        self.assertEqual(result['action'], 'review')
        self.assertIsNone(result['passage_id'])

    def test_unknown_issuer_does_not_select_passage(self):
        self.assertIsNone(retrieve_ranked('unknown', self.corpus, 'What terminal number do I provide?'))

    def test_ranked_curated_returns_the_selected_source_verbatim(self):
        result = triage('I received no cash. Which ATM ID do I provide?', 'other', 'v3',
                        'deberta', classifier=lambda _: ('no_cash', .9), retrieval='ranked', curated=True)
        self.assertEqual(result['passage_id'], 'atm-other-id')
        self.assertEqual(result['draft'], result['evidence'])
        self.assertEqual(result['generation_status'], 'curated')

    def test_balance_question_is_not_answered_by_the_atm_id_passage(self):
        for issuer in ('kotak', 'other'):
            for tail in ('Can the ATM print my balance?', 'I want to print my balance',
                         'Tell me whether the withdrawal is insured', 'Is my card blocked now',
                         'Can a branch issue a replacement card today?', 'What are the branch opening hours?',
                         'Could you send me a new card from the bank branch?'):
                with self.subTest(issuer=issuer, tail=tail):
                    self.assertIsNone(retrieve_ranked(issuer, self.corpus, 'The ATM kept my card. ' + tail))
