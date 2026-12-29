"""Document ingestion, lexical retrieval, and extractive Q&A.

The pipeline performs no network requests and does not generate new claims.
Every displayed answer passage is verbatim text from a locally loaded document.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log
from pathlib import Path
import re

MAX_FILE_BYTES = 1_000_000
STOP_WORDS = frozenset("""
a an and are as at be been being by can could did do does for from had has have
how i if in into is it its me my of on or our please should so than that the their
them there these they this to us was were what when where which who why will
with would you your tell about explain
""".split())


def tokenize(text: str) -> list[str]:
    """Return normalized word tokens, omitting common question/filler words."""
    return [
        token for token in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
        if token not in STOP_WORDS
    ]


@dataclass(frozen=True)
class Chunk:
    source: str
    start_line: int
    end_line: int
    text: str

    @property
    def citation(self) -> str:
        end = "" if self.start_line == self.end_line else f"-L{self.end_line}"
        return f"[{self.source}:L{self.start_line}{end}]"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    passages: tuple[SearchHit, ...]
    note: str

    def render(self) -> str:
        if not self.passages:
            return self.note
        excerpts = [
            f"{hit.chunk.citation}\n{hit.chunk.text}"
            for hit in self.passages
        ]
        return f"{self.note}\n\n" + "\n\n".join(excerpts)


def chunk_text(source: str, text: str, max_chars: int = 800) -> list[Chunk]:
    """Split at blank lines, retaining original 1-based line coordinates.

    Long blocks are split at line boundaries, never in the middle of a line,
    so every source citation can be verified by opening the cited file.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    chunks: list[Chunk] = []
    pending: list[str] = []
    start = 1

    def flush() -> None:
        nonlocal pending
        if pending:
            body = "\n".join(pending)
            if tokenize(body):
                chunks.append(Chunk(source, start, start + len(pending) - 1, body))
            pending = []

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            flush()
            continue
        if pending and len("\n".join(pending)) + 1 + len(line) > max_chars:
            flush()
        if not pending:
            start = line_number
        pending.append(line)
    flush()
    return chunks


def load_documents(root: Path | str) -> list[Chunk]:
    """Ingest UTF-8 .txt and .md files below root in stable alphabetical order."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        # Avoid symlinks (including symlinked parent directories) and binary inputs.
        if path.is_symlink() or not path.is_file() or path.suffix.casefold() not in {".txt", ".md"}:
            continue
        if any(parent.is_symlink() for parent in path.parents if parent != root):
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"File exceeds {MAX_FILE_BYTES:,} bytes: {path.relative_to(root)}")
        try:
            body = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Not a UTF-8 text document: {path.relative_to(root)}") from exc
        chunks.extend(chunk_text(path.relative_to(root).as_posix(), body))
    return chunks


class Retriever:
    """In-memory BM25 index with an explicit keyword evidence gate."""

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.2, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1")
        self.chunks = tuple(chunks)
        self.k1 = k1
        self.b = b
        self.counts = tuple(Counter(tokenize(chunk.text)) for chunk in self.chunks)
        self.lengths = tuple(sum(counts.values()) for counts in self.counts)
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        self.document_frequency: Counter[str] = Counter()
        for counts in self.counts:
            self.document_frequency.update(counts.keys())

    def _score(self, index: int, terms: frozenset[str]) -> tuple[float, tuple[str, ...]]:
        counts = self.counts[index]
        matched = tuple(sorted(term for term in terms if counts[term]))
        if not matched or not self.avg_length:
            return 0.0, matched

        normalizer = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avg_length)
        score = 0.0
        for term in matched:
            df = self.document_frequency[term]
            idf = log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
            frequency = counts[term]
            score += idf * frequency * (self.k1 + 1) / (frequency + normalizer)
        return score, matched

    def search(self, question: str, *, top_k: int = 3) -> list[SearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        terms = frozenset(tokenize(question))
        if not terms:
            return []

        hits: list[SearchHit] = []
        for index, chunk in enumerate(self.chunks):
            score, matched = self._score(index, terms)
            # Refuse passages with thin keyword overlap. This is a heuristic,
            # not a semantic confidence score or a guarantee of entailment.
            required_matches = 2 if len(terms) >= 3 else 1
            if len(matched) < required_matches or len(matched) / len(terms) < 0.4:
                continue
            hits.append(SearchHit(chunk, score, matched))

        hits.sort(key=lambda hit: (-hit.score, hit.chunk.source, hit.chunk.start_line))
        if not hits:
            return []
        # Keep nearby strong matches, not unrelated low-ranked results.
        floor = hits[0].score * 0.45
        return [hit for hit in hits if hit.score >= floor][:top_k]

    def answer(self, question: str, *, top_k: int = 3) -> Answer:
        hits = tuple(self.search(question, top_k=top_k))
        if not hits:
            return Answer((), "I couldn't find enough evidence in the loaded documents to answer that.")
        return Answer(
            hits,
            "Relevant evidence from your documents (retrieval-only; not a generated answer):",
        )
