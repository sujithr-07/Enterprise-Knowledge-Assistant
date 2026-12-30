
import pytest

from src.config import SearchConfig


def test_default_configuration():

    config = SearchConfig()

    assert config.use_vector is True
    assert config.use_bm25 is True
    assert config.use_reranker is True
    assert config.top_k == 5


def test_bm25_can_be_disabled():

    config = SearchConfig(
        use_vector=True,
        use_bm25=False,
        use_reranker=False
    )

    assert config.use_bm25 is False


def test_reranker_can_be_disabled():

    config = SearchConfig(
        use_reranker=False
    )

    assert config.use_reranker is False


def test_custom_top_k():

    config = SearchConfig(
        top_k=3
    )

    assert config.top_k == 3


def test_invalid_top_k():

    with pytest.raises(ValueError):

        SearchConfig(
            top_k=0
        )


def test_invalid_candidate_k():

    with pytest.raises(ValueError):

        SearchConfig(
            top_k=10,
            candidate_k=5
        )


def test_at_least_one_retriever_required():

    with pytest.raises(ValueError):

        SearchConfig(
            use_vector=False,
            use_bm25=False
        )


def test_invalid_switch_type():

    with pytest.raises(ValueError):

        SearchConfig(
            use_bm25="yes"
        )
