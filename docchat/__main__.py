"""Command-line interface for document Q&A."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .retrieval import Retriever, load_documents


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Find cited evidence in local Markdown and text documents."
    )
    parser.add_argument("--docs", type=Path, required=True, help="directory of UTF-8 .txt or .md files")
    parser.add_argument("--question", "-q", help="answer one question and exit")
    parser.add_argument("--top-k", type=int, default=3, help="maximum number of evidence chunks")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        chunks = load_documents(args.docs)
    except (OSError, ValueError) as exc:
        print(f"Could not load documents: {exc}", file=sys.stderr)
        return 2
    if not chunks:
        print("No readable Markdown or text evidence found. Add a document first.", file=sys.stderr)
        return 2

    retriever = Retriever(chunks)
    if args.question is not None:
        print(retriever.answer(args.question, top_k=args.top_k).render())
        return 0

    print(f"Indexed {len(chunks)} passages. Ask a question; type :quit to exit.")
    print("Offline extractive mode. Questions are independent.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0
        if question.casefold() in {":quit", ":exit"}:
            print("Goodbye.")
            return 0
        if not question:
            continue
        print(retriever.answer(question, top_k=args.top_k).render())


if __name__ == "__main__":
    raise SystemExit(main())
