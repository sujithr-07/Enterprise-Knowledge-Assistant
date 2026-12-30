
# Enterprise Knowledge Assistant

## Task 1: Corpus and Indexing

A document ingestion pipeline for scientific research
papers and employee information.

### Supported formats

- PDF
- DOCX
- CSV

### Knowledge domains

- Artificial Intelligence
- Blockchain
- Time Travel and Theoretical Physics
- Employee Information

### Features

- Document extraction
- CSV row-to-text conversion
- Text chunking with overlap
- Stable chunk identifiers
- SHA-256 file hashing
- Metadata preservation
- Incremental ingestion
- Unchanged-file detection
- JSONL index storage

### Installation

```bash
pip install -r requirements.txt
```

### Run ingestion

```bash
python -m src.ingestion
```

### Index output

- index/chunks.jsonl
- index/manifest.json


# Task 2: Hybrid Search and Reranker

## Retrieval Components

1. Semantic vector search
2. BM25 keyword retrieval
3. Reciprocal Rank Fusion
4. Cross-encoder reranking

## Configuration

- use_vector: Enable or disable vector retrieval.
- use_bm25: Enable or disable BM25.
- use_reranker: Enable or disable reranking.
- top_k: Number of final results.
- candidate_k: Number of candidates before reranking.

## Evaluation

Four configurations are evaluated using 10 questions.

- Vector only
- BM25 only
- Hybrid
- Hybrid + Reranker

Metric: Hit@5

Latency: Average query retrieval time.

Results are saved to:

index/evaluation_results.csv

## Tests

Run:

pytest -v

## Execute evaluation

python -m src.evaluation
