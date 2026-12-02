import unittest

from starter import read_records, triage


class RoutingBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.guidance = read_records("data/guidance.json")

    def test_missing_guidance_requires_review(self):
        result = triage("The ATM kept my card", "other", [])
        self.assertEqual(result["label"], "card_retained")
        self.assertEqual(result["action"], "review")
        self.assertIsNone(result["passage_id"])

    def test_two_issues_require_review_before_issuer(self):
        result = triage("It kept my card and gave me less cash", "unknown", self.guidance)
        self.assertEqual(result["label"], "review")
        self.assertEqual(result["action"], "review")
        self.assertIsNone(result["passage_id"])

    def test_whitespace_asks_for_description(self):
        result = triage(" \n\t ", "kotak", self.guidance)
        self.assertEqual(result["label"], "review")
        self.assertEqual(result["action"], "ask_description")
        self.assertIsNone(result["passage_id"])


if __name__ == "__main__":
    unittest.main()
