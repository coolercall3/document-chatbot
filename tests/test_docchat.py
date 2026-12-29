"""Standard-library regression tests for grounding and retrieval."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from docchat.retrieval import Retriever, chunk_text, load_documents, tokenize

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = ROOT / "sample_docs"


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Retriever(load_documents(SAMPLE_DOCS))

    def test_relevance_ranking(self):
        hits = self.index.search("How many days of paid annual leave?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "team-handbook.md")
        self.assertIn("20 days", hits[0].chunk.text)

    def test_warehouse_question_returns_operational_evidence(self):
        result = self.index.answer("When do inventory counts take place?")
        self.assertIn("Friday", result.render())
        self.assertIn("warehouse-guide.txt", result.render())

    def test_expenses(self):
        answer = self.index.answer("When must employees submit expenses?")
        self.assertIn("30 days", answer.render())
        self.assertIn("expense-policy.md", answer.render())

    def test_no_evidence_abstains(self):
        answer = self.index.answer("How does nuclear fusion power a submarine?")
        self.assertEqual(answer.passages, ())
        self.assertIn("couldn't find enough evidence", answer.render())

    def test_weak_overlap_abstains(self):
        answer = self.index.answer("What is the annual elephant migration distance?")
        self.assertFalse(answer.passages)

    def test_every_citation_is_verbatim_and_resolvable(self):
        answer = self.index.answer("What approval is needed for purchase orders?")
        self.assertTrue(answer.passages)
        for hit in answer.passages:
            chunk = hit.chunk
            lines = (SAMPLE_DOCS / chunk.source).read_text(encoding="utf-8").splitlines()
            self.assertEqual(chunk.text, "\n".join(lines[chunk.start_line - 1:chunk.end_line]))
            self.assertIn(chunk.citation, answer.render())

    def test_stable_tie_breaking(self):
        chunks = chunk_text("b.txt", "Green apples") + chunk_text("a.txt", "Green apples")
        hits = Retriever(chunks).search("green apples")
        self.assertEqual([hit.chunk.source for hit in hits], ["a.txt", "b.txt"])

    def test_top_k_limit(self):
        self.assertEqual(len(self.index.search("leave", top_k=1)), 1)
        with self.assertRaises(ValueError):
            self.index.search("leave", top_k=0)

    def test_tokenization(self):
        self.assertEqual(tokenize("What is the LEAVE policy?"), ["leave", "policy"])

    def test_chunk_line_boundaries(self):
        chunks = chunk_text("sample.txt", "First line\n\nSecond line\nThird line", max_chars=14)
        self.assertEqual([(c.start_line, c.end_line) for c in chunks], [(1, 1), (3, 3), (4, 4)])

    def test_ingest_nested_supported_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "nested" / "readme.MD").write_text("One useful fact", encoding="utf-8")
            (root / "ignore.csv").write_text("Ignored", encoding="utf-8")
            result = load_documents(root)
            self.assertEqual([c.source for c in result], ["nested/readme.MD"])

    def test_missing_directory(self):
        with self.assertRaises(ValueError):
            load_documents(ROOT / "does-not-exist")


class CliTests(unittest.TestCase):
    def test_module_entrypoint(self):
        result = subprocess.run(
            [sys.executable, "-m", "docchat", "--docs", "sample_docs",
             "-q", "How many days of paid annual leave?"],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        self.assertIn("20 days", result.stdout)
        self.assertIn("[team-handbook.md:L3]", result.stdout)

    def test_interactive_entrypoint(self):
        result = subprocess.run(
            [sys.executable, "-m", "docchat", "--docs", "sample_docs"],
            cwd=ROOT, input="When do inventory counts take place?\n:quit\n",
            text=True, capture_output=True, check=True,
        )
        self.assertIn("Friday", result.stdout)
        self.assertIn("Goodbye.", result.stdout)

    def test_invalid_input_directory_exit(self):
        result = subprocess.run(
            [sys.executable, "-m", "docchat", "--docs", "missing-folder", "-q", "leave"],
            cwd=ROOT, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Could not load documents", result.stderr)


if __name__ == "__main__":
    unittest.main()
