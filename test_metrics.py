import unittest
from evaluate import score_sources


class MetricsTest(unittest.TestCase):
    def test_duplicate_sources(self):
        scores = score_sources(["a", "a", "b"], ["a", "b"], 3)
        self.assertAlmostEqual(scores["precision_at_k"], 2 / 3)
        self.assertEqual(scores["recall_at_k"], 1)

    def test_no_match(self):
        self.assertEqual(score_sources(["x"], ["a"], 3)["f1_at_k"], 0)


if __name__ == "__main__":
    unittest.main()
