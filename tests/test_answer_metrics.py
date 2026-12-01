import unittest

from rag.answer_metrics import score_answer


class AnswerMetricTests(unittest.TestCase):
    def test_citations_and_normalization(self):
        self.assertEqual(
            score_answer("The United States. [1][2]", "United States"),
            {"em": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
        )

    def test_partial_overlap_with_repeated_tokens(self):
        score = score_answer("John John Smith", "John Smith")
        self.assertEqual((score["em"], score["recall"]), (0.0, 1.0))
        self.assertAlmostEqual(score["precision"], 2 / 3)
        self.assertAlmostEqual(score["f1"], 0.8)

    def test_boolean_answers_do_not_get_partial_credit(self):
        self.assertEqual(score_answer("yes", "no")["f1"], 0.0)
        self.assertEqual(score_answer("yes indeed", "yes")["recall"], 0.0)
