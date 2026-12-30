
import json
import re
from pathlib import Path

import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import DEFAULT_CONFIG


EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


def tokenize(text):
    """
    Convert text into lowercase tokens.
    """
    return re.findall(r"\b\w+\b", text.lower())


def reciprocal_rank_fusion(rankings, k=60):
    """
    Combine multiple ranked lists using
    Reciprocal Rank Fusion.

    RRF score = sum(1 / (k + rank))
    """

    if k <= 0:
        raise ValueError("RRF k must be positive")

    scores = {}

    for ranking in rankings:

        for rank, doc_id in enumerate(
            ranking,
            start=1
        ):

            scores[doc_id] = (
                scores.get(doc_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )


class HybridSearch:

    def __init__(
        self,
        index_path="index/chunks.jsonl",
        config=None
    ):

        self.config = config or DEFAULT_CONFIG

        # Load indexed documents
        self.documents = self.load_documents(
            index_path
        )

        if not self.documents:
            raise ValueError(
                "No indexed documents found"
            )

        # Create document ID mapping
        self.doc_ids = [
            doc["chunk_id"]
            for doc in self.documents
        ]

        if len(set(self.doc_ids)) != len(self.doc_ids):
            raise ValueError(
                "Duplicate chunk IDs found in index"
            )

        self.doc_map = {
            doc["chunk_id"]: doc
            for doc in self.documents
        }

        self.texts = [
            doc["text"]
            for doc in self.documents
        ]

        # Initialize BM25
        self.bm25 = BM25Okapi(
            [
                tokenize(text)
                for text in self.texts
            ]
        )

        # Initialize vector search only when enabled
        self.model = None
        self.embeddings = None

        if self.config.use_vector:

            self.model = SentenceTransformer(
                EMBEDDING_MODEL
            )

            self.embeddings = self.model.encode(
                self.texts,
                normalize_embeddings=True,
                show_progress_bar=True
            )

        # Reranker is loaded only when required
        self.reranker = None

    @staticmethod
    def load_documents(index_path):
        """
        Load JSONL chunks from Task 1 index.
        """

        path = Path(index_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Index not found: {path}"
            )

        documents = []

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():

                    documents.append(
                        json.loads(line)
                    )

        return documents

    def vector_search(self, query, limit):
        """
        Semantic similarity retrieval.
        """

        if self.model is None:
            raise RuntimeError(
                "Vector search is disabled"
            )

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        scores = np.dot(
            self.embeddings,
            query_embedding
        )

        top_indices = np.argsort(
            -scores,
            kind="stable"
        )[:limit]

        return [
            self.doc_ids[index]
            for index in top_indices
        ]

    def keyword_search(self, query, limit):
        """
        BM25 keyword retrieval.
        """

        scores = self.bm25.get_scores(
            tokenize(query)
        )

        top_indices = np.argsort(
            -scores,
            kind="stable"
        )[:limit]

        return [
            self.doc_ids[index]
            for index in top_indices
        ]

    def search(self, query):
        """
        Retrieve candidates using the selected
        vector, BM25 or hybrid strategy.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query must be a non-empty string"
            )

        limit = min(
            self.config.candidate_k,
            len(self.documents)
        )

        vector_ranking = []
        bm25_ranking = []

        # Vector retrieval
        if self.config.use_vector:

            vector_ranking = self.vector_search(
                query,
                limit
            )

        # BM25 retrieval
        if self.config.use_bm25:

            bm25_ranking = self.keyword_search(
                query,
                limit
            )

        # Hybrid retrieval with RRF
        if (
            self.config.use_vector
            and self.config.use_bm25
        ):

            fused_results = reciprocal_rank_fusion(
                [
                    vector_ranking,
                    bm25_ranking
                ],
                k=self.config.rrf_k
            )

            candidate_ids = [
                doc_id
                for doc_id, score in fused_results[:limit]
            ]

        # Vector only
        elif self.config.use_vector:

            candidate_ids = vector_ranking

        # BM25 only
        else:

            candidate_ids = bm25_ranking

        return [
            self.doc_map[doc_id]
            for doc_id in candidate_ids
        ]

    def retrieve(self, query):
        """
        Complete retrieval pipeline:

        1. Retrieve candidates.
        2. Optionally rerank candidates.
        3. Return top_k results.
        """

        candidates = self.search(query)

        if self.config.use_reranker:

            if self.reranker is None:

                from src.reranker import DocumentReranker

                self.reranker = DocumentReranker()

            results = self.reranker.rerank(
                query=query,
                documents=candidates,
                top_k=self.config.top_k
            )

        else:

            results = candidates[
                :self.config.top_k
            ]

        return results
