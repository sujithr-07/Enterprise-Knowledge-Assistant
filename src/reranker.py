
from sentence_transformers import CrossEncoder


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class DocumentReranker:

    def __init__(self):

        self.model = CrossEncoder(
            RERANKER_MODEL
        )

    def rerank(
        self,
        query,
        documents,
        top_k=5
    ):

        if not documents:
            return []

        pairs = [
            (query, doc["text"])
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        results = []

        for document, score in ranked[:top_k]:

            result = document.copy()

            result["reranker_score"] = float(score)

            results.append(result)

        return results
