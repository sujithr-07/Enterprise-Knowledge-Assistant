
from dataclasses import dataclass


@dataclass
class SearchConfig:
    """
    Configuration for retrieval and reranking.
    """

    use_vector: bool = True
    use_bm25: bool = True
    use_reranker: bool = True

    top_k: int = 5
    candidate_k: int = 50
    rrf_k: int = 60

    def __post_init__(self):

        # Validate boolean switches
        for name in (
            "use_vector",
            "use_bm25",
            "use_reranker"
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(
                    f"{name} must be boolean"
                )

        # At least one retrieval method is required
        if not self.use_vector and not self.use_bm25:
            raise ValueError(
                "At least one retrieval method "
                "must be enabled"
            )

        # Validate top_k
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        # Validate candidate_k
        if (
            isinstance(self.candidate_k, bool)
            or not isinstance(self.candidate_k, int)
            or self.candidate_k <= 0
        ):
            raise ValueError(
                "candidate_k must be a positive integer"
            )

        if self.candidate_k < self.top_k:
            raise ValueError(
                "candidate_k must be greater than "
                "or equal to top_k"
            )

        # Validate RRF constant
        if (
            isinstance(self.rrf_k, bool)
            or not isinstance(self.rrf_k, int)
            or self.rrf_k <= 0
        ):
            raise ValueError(
                "rrf_k must be a positive integer"
            )


# Default configuration
DEFAULT_CONFIG = SearchConfig(
    use_vector=True,
    use_bm25=True,
    use_reranker=True,
    top_k=5,
    candidate_k=50,
    rrf_k=60
)
