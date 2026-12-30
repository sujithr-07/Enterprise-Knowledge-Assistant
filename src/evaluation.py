
import csv
import time

from src.config import SearchConfig
from src.search import HybridSearch


# Change these filenames to match your actual documents.
QUESTIONS = [
    {
        "question": "Explain the Transformer architecture.",
        "relevant_source": "1.pdf"
    },
    {
        "question": "How does BERT learn language representations?",
        "relevant_source": "1.pdf"
    },
    {
        "question": "Explain deep residual learning.",
        "relevant_source": "deep_residual_learning.pdf"
    },
    {
        "question": "How do generative adversarial networks work?",
        "relevant_source": "generative_ai_research.docx"
    },
    {
        "question": "Explain blockchain technology and consensus.",
        "relevant_source": "blockchain_research.docx"
    },
    {
        "question": "What is the Bitcoin peer-to-peer electronic cash system?",
        "relevant_source": "bitcoin_whitepaper.pdf"
    },
    {
        "question": "Explain Ethereum smart contracts.",
        "relevant_source": "ethereum_whitepaper.pdf"
    },
    {
        "question": "What are wormholes in spacetime?",
        "relevant_source": "wormholes_in_spacetime.pdf"
    },
    {
        "question": "What are closed timelike curves?",
        "relevant_source": "8.docx"
    },
    {
        "question": "What is the employee directory?",
        "relevant_source": "10.csv"
    }
]


CONFIGURATIONS = {
    "Vector only": SearchConfig(
        use_vector=True,
        use_bm25=False,
        use_reranker=False,
        top_k=5
    ),

    "BM25 only": SearchConfig(
        use_vector=False,
        use_bm25=True,
        use_reranker=False,
        top_k=5
    ),

    "Hybrid": SearchConfig(
        use_vector=True,
        use_bm25=True,
        use_reranker=False,
        top_k=5
    ),

    "Hybrid + Reranker": SearchConfig(
        use_vector=True,
        use_bm25=True,
        use_reranker=True,
        top_k=5,
        candidate_k=50
    )
}


def evaluate_configuration(name, config):

    engine = HybridSearch(config=config)

    hits = 0
    total_latency = 0

    for item in QUESTIONS:

        start = time.perf_counter()

        results = engine.retrieve(
            item["question"]
        )

        latency = time.perf_counter() - start

        total_latency += latency

        expected_source = item["relevant_source"]

        found = any(
            result["metadata"]["source"].endswith(
                expected_source
            )
            for result in results[:5]
        )

        if found:
            hits += 1

        print(
            f"{name} | {item['question'][:35]} | "
            f"Hit: {found} | {latency:.3f}s"
        )

    hit_rate = hits / len(QUESTIONS)

    average_latency = (
        total_latency / len(QUESTIONS)
    )

    return {
        "configuration": name,
        "hit_at_5": hit_rate,
        "latency": average_latency
    }


def main():

    results = []

    for name, config in CONFIGURATIONS.items():

        print("\nEvaluating:", name)

        result = evaluate_configuration(
            name,
            config
        )

        results.append(result)

    print("\n" + "=" * 75)

    print("CONFIGURATION COMPARISON")

    print("=" * 75)

    print(
        f"{'Configuration':<25}"
        f"{'Hit@5':<15}"
        f"{'Latency (s)':<15}"
    )

    print("-" * 55)

    for result in results:

        print(
            f"{result['configuration']:<25}"
            f"{result['hit_at_5'] * 100:<15.2f}"
            f"{result['latency']:<15.4f}"
        )

    best = max(
        results,
        key=lambda x: (
            x["hit_at_5"],
            -x["latency"]
        )
    )

    print("\nRecommended configuration:")
    print(best["configuration"])

    with open(
        "index/evaluation_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "configuration",
                "hit_at_5",
                "latency"
            ]
        )

        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
