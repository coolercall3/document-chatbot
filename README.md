# DocChat | Evidence-first document Q&A

A Python portfolio project demonstrating a retrieval-first architecture for asking
questions about a directory of documents. It returns **verbatim excerpts with
file and line citations**, not fabricated answers. The initial version is a
fully offline, extractive retrieval chatbot: it does not call an LLM or require
an API key, a database server, or third-party packages.

The included examples are entirely fictional.

## Run locally

Requires Python 3.10 or later. Clone this repository and enter its root directory.

```bash
# Ask a one-off question
python -m docchat --docs sample_docs -q "How many days of paid annual leave?"

# Start interactive Q&A
python -m docchat --docs sample_docs

# Run regression and entry-point tests
python -m unittest discover -s tests -v
```

Type `:quit` to exit the interactive session. Use `--top-k 1` for the strongest
passage only. To ask about your own documents, put UTF-8 text or Markdown files
in a local folder and point `--docs` to it. Keep sensitive documents outside
version control (the optional `private_docs/` directory is ignored by Git).

### Example output

```text
Relevant evidence from your documents (retrieval-only; not a generated answer):

[team-handbook.md:L3]
Annual leave: Employees receive 20 days of paid annual leave per calendar year.
```

Each citation maps directly to the original file and 1-based line range.
If a question has insufficient keyword overlap with the indexed text, the
assistant says it could not find enough evidence instead of inventing a claim.

## Retrieval evaluation

Run a reproducible, offline benchmark against the fictional sample documents:

```bash
python -m docchat.evaluate --docs sample_docs --cases evaluation/sample_cases.json
```

The JSON report includes citation-level hit rate@k, mean reciprocal rank (MRR@k),
and abstention accuracy. Each case labels one exact relevant passage citation
or `null` when no evidence should be found. A miss contributes zero to MRR;
unanswerable questions are evaluated separately. Undefined metrics are reported
as JSON null. The process exits with status 1 if any case fails, or 2 for invalid
input. Use `--top-k` to compare retrieval depths.

The eight example cases (six answerable, two unanswerable) are a small smoke
benchmark: all eight pass at k=3, with hit rate, MRR, and abstention accuracy
of 1.0. These are not general accuracy claims. Add independently labeled
questions and more difficult queries before comparing other retrieval methods.

## Architecture

```text
UTF-8 .txt and .md files
       │
       ▼
Ingestion → paragraph/line-aware chunks (source and line bounds)
       │
       ▼
Normalization + BM25 lexical index
       │
       ├─ user question → normalized keywords
       ▼
Rank matches → minimum keyword evidence gate → top-k
       │
       ▼
Verbatim passages + source line citations, or abstention
```

* **Ingestion:** Recursively discovers supported formats in stable order,
  skips symlinks, rejects oversized (over 1 MB) and invalid UTF-8 inputs.
* **Chunking:** Preserves original contiguous line spans and groups paragraphs
  for context. Long paragraphs split only at line boundaries.
* **Retrieval:** Okapi BM25 uses term frequency, inverse document frequency and
  document-length normalization. It ranks exact word hits rather than neural
  embeddings. The index stays in memory.
* **Evidence guard:** Requires enough shared question terms, then filters
  weaker hits. This is a lexical heuristic, not verified semantic confidence.
* **Answering:** Displays unchanged source text with citations. No model
  generation or network requests are involved.

## Project layout

```
docchat/           # Importable code and command-line entry point
  __init__.py
  __main__.py
  retrieval.py    # Data structures, ingestion, chunking, BM25, answer renderer
  evaluate.py     # Citation-based metrics and regression benchmark CLI
sample_docs/      # Fictional handbook, warehouse guide and expense policy
evaluation/       # Labeled fictional benchmark cases
tests/            # Unit, integration and CLI regression tests
```

## Interview discussion

* Why BM25 instead of TF-IDF cosine similarity? Term-frequency saturation and
  document-length normalization help prevent long paragraphs dominating results.
* How is an answer traceable? Chunks preserve the original filename and line
  range. Tests compare every returned excerpt against the actual file.
* How does the chatbot handle missing evidence? It abstains when the minimum
  lexical overlap gate is not met. This reduces unsupported answers, though
  some paraphrases will be missed.
* How would you scale this? Persist the index, add incremental document
  updates, and evaluate retrieval with labeled questions before adding semantic
  search or a local language model.
* What does a future RAG generation layer need? A bounded context, explicit
  source IDs, treatment of document text as untrusted data, citation
  validation, abstention, and evaluation against ground truth.

## Limitations and next steps

* Exact word retrieval does not reliably understand synonyms, indirect
  questions, or multi-hop reasoning. Questions are independent; the system
  does not resolve conversational pronouns.
* Only UTF-8 text and Markdown are supported. PDF parsing and OCR are future
  improvements.
* The index is in memory and intended for a small local collection. It is not
  a production multi-user service.
* An eventual LLM adapter should be opt-in, preserve privacy and provenance,
  and never claim an excerpt proves something it does not.
* No model calls, claims of independent authorship, or automated application
  actions are part of this project.

## Development transparency

This portfolio project was created with AI-assisted development. The code,
tests, and sample documents are provided as an educational foundation to
review, run, modify, and discuss.
