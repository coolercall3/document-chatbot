"""Offline retrieval benchmark against labeled citation targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .retrieval import Retriever, load_documents


def evaluate(index: Retriever, cases: list[dict], top_k: int = 3) -> dict:
    """Measure hit rate/MRR for answerable queries and abstention on negatives.

    Each case has a question and either an exact expected chunk citation or null
    (no evidence expected). Reject stale labels rather than count them as misses.
    MRR includes answerable misses as zero and excludes unanswerable questions.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark must be a nonempty JSON array")
    known = {chunk.citation for chunk in index.chunks}
    results = []
    answerable = negative = hits = abstained = 0
    reciprocal_rank = 0.0
    for case in cases:
        if (not isinstance(case, dict) or
                not isinstance(case.get("question"), str) or
                not case["question"].strip() or "citation" not in case):
            raise ValueError("Each case needs a nonempty question and a citation or null")
        question, expected = case["question"], case["citation"]
        if expected is not None and (not isinstance(expected, str) or expected not in known):
            raise ValueError(f"Unknown citation label: {expected!r}")
        retrieved = [hit.chunk.citation for hit in index.search(question, top_k=top_k)]
        rank = retrieved.index(expected) + 1 if expected in retrieved else None
        if expected is None:
            negative += 1
            passed = not retrieved
            abstained += passed
        else:
            answerable += 1
            passed = rank is not None
            hits += passed
            reciprocal_rank += 1 / rank if rank else 0.0
        results.append({"question": question, "expected": expected,
                        "retrieved": retrieved, "rank": rank, "passed": passed})
    return {
        "top_k": top_k, "answerable_cases": answerable, "unanswerable_cases": negative,
        "hit_rate_at_k": hits / answerable if answerable else None,
        "mrr_at_k": reciprocal_rank / answerable if answerable else None,
        "abstention_accuracy": abstained / negative if negative else None,
        "passed": all(row["passed"] for row in results), "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate local citation retrieval on labeled questions.")
    parser.add_argument("--docs", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path, help="JSON benchmark cases")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        chunks = load_documents(args.docs)
        if not chunks:
            raise ValueError("No readable document evidence found")
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        report = evaluate(Retriever(chunks), cases, args.top_k)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
