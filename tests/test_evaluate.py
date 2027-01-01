"""Regression tests for labeled retrieval evaluation."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from docchat.evaluate import evaluate
from docchat.retrieval import Retriever, chunk_text

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.index = Retriever(chunk_text("a.txt", "Green apples") +
                               chunk_text("b.txt", "Green apples"))

    def test_rank_and_abstention_metrics(self):
        report = evaluate(self.index, [
            {"question": "Green apples", "citation": "[b.txt:L1]"},
            {"question": "Polar bears", "citation": None},
        ], top_k=2)
        self.assertTrue(report["passed"])
        self.assertEqual(report["mrr_at_k"], 0.5)
        self.assertEqual(report["hit_rate_at_k"], 1.0)
        self.assertEqual(report["abstention_accuracy"], 1.0)

    def test_miss_and_false_positive_count_as_failures(self):
        report = evaluate(self.index, [
            {"question": "Green apples", "citation": "[b.txt:L1]"},
            {"question": "Green apples", "citation": None},
        ], top_k=1)
        self.assertFalse(report["passed"])
        self.assertEqual(report["mrr_at_k"], 0.0)
        self.assertEqual(report["hit_rate_at_k"], 0.0)
        self.assertEqual(report["abstention_accuracy"], 0.0)

    def test_unavailable_metric_is_null_not_perfect(self):
        report = evaluate(self.index, [{"question": "Polar bears", "citation": None}])
        self.assertIsNone(report["hit_rate_at_k"])
        self.assertIsNone(report["mrr_at_k"])

    def test_stale_label_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown citation label"):
            evaluate(self.index, [{"question": "Green apples", "citation": "[a.txt:L2]"}])

    def test_invalid_schema_rejected(self):
        for cases in ([], {}, [{"question": "Green apples"}]):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                evaluate(self.index, cases)

    def test_benchmark_module_cli(self):
        result = subprocess.run(
            [sys.executable, "-m", "docchat.evaluate", "--docs", "sample_docs",
             "--cases", "evaluation/sample_cases.json"],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        report = json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["answerable_cases"], 6)
        self.assertEqual(report["unanswerable_cases"], 2)
        self.assertEqual(report["hit_rate_at_k"], 1.0)
        self.assertEqual(report["abstention_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
