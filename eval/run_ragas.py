from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.citations import build_citation_source, enforce_citations
from src.llm import LLMClient
from src.search import HybridSearch

load_dotenv()

GOLDEN_PATH = Path(os.getenv("GOLDEN_PATH", "data/eval/golden.jsonl"))
INDEX_PATH = os.getenv("INDEX_PATH", "index/chunks.jsonl")
OUT_PATH = Path(os.getenv("OUT_PATH", "eval/results/baseline.json"))
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def make_judge_llm():
    """Groq chat model, via the OpenAI-compatible SDK.
    No OpenAI key is used — the base_url points to Groq."""
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY"),
    )
    return llm_factory(JUDGE_MODEL, client=client)


def make_local_embeddings():
    """Local embeddings — Groq has no embeddings endpoint.
    Uses the same MiniLM model the repo already depends on."""
    return HuggingFaceEmbeddings(model=EMBED_MODEL)


def load_golden(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_system(question: str, search: HybridSearch, llm: LLMClient) -> Dict[str, Any]:
    results = search.retrieve(question)
    contexts = [r["text"] for r in results]

    if not results:
        return {"answer": "No relevant documents found.", "contexts": [], "results": []}

    citation_sources = [build_citation_source(d) for d in results]
    try:
        raw = llm.generate_answer(question, citation_sources)
    except Exception as exc:
        return {"answer": f"LLM failed: {exc}", "contexts": contexts, "results": results}

    answer = enforce_citations(raw, citation_sources)
    return {"answer": answer, "contexts": contexts, "results": results}


def main() -> None:
    golden = load_golden(GOLDEN_PATH)
    search = HybridSearch(index_path=INDEX_PATH)
    llm = LLMClient()

    samples: List[SingleTurnSample] = []
    raw_rows: List[Dict[str, Any]] = []

    for row in golden:
        out = run_system(row["question"], search, llm)
        raw_rows.append(
            {
                "id": row["id"],
                "domain": row.get("domain"),
                "type": row.get("type"),
                "question": row["question"],
                "answer": out["answer"],
                "contexts": out["contexts"],
                "ground_truth": row.get("ground_truth"),
                "retrieved_chunk_ids": [r.get("chunk_id") for r in out["results"]],
                "expected_chunk_ids": row.get("ground_truth_chunk_ids", []),
            }
        )
        samples.append(
            SingleTurnSample(
                user_input=row["question"],
                response=out["answer"],
                retrieved_contexts=out["contexts"],
                reference=row.get("ground_truth"),
            )
        )

    judge = make_judge_llm()
    local_embeddings = make_local_embeddings()

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    dataset = EvaluationDataset(samples=samples)
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge,
        embeddings=local_embeddings,          # critical — otherwise RAGAS reaches for OpenAI
        run_config=RunConfig(max_workers=2),  # Groq free tier ~30 RPM
    )

    df = result.to_pandas()
    summary = {
        "n_questions": len(golden),
        "judge_model": JUDGE_MODEL,
        "embed_model": EMBED_MODEL,
        "metrics": {
            "faithfulness": float(df["faithfulness"].mean()),
            "answer_relevancy": float(df["answer_relevancy"].mean()),
            "context_precision": float(df["context_precision"].mean()),
            "context_recall": float(df["context_recall"].mean()),
        },
        "per_question": df.to_dict(orient="records"),
        "raw": raw_rows,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()