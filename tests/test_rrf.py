
import pytest

from src.search import reciprocal_rank_fusion


def test_rrf_combines_rankings():

    ranking1 = ["A", "B", "C"]
    ranking2 = ["B", "A", "D"]

    results = reciprocal_rank_fusion(
        [ranking1, ranking2],
        k=60
    )

    result_ids = [
        doc_id
        for doc_id, score in results
    ]

    # A and B should be ranked above C and D.
    assert result_ids[0] in ("A", "B")
    assert result_ids[1] in ("A", "B")

    assert set(result_ids) == {
        "A", "B", "C", "D"
    }


def test_rrf_scores_are_correct():

    results = reciprocal_rank_fusion(
        [
            ["A", "B"],
            ["A", "C"]
        ],
        k=60
    )

    scores = dict(results)

    expected_a = (1 / 61) + (1 / 61)
    expected_b = 1 / 62
    expected_c = 1 / 62

    assert scores["A"] == pytest.approx(expected_a)
    assert scores["B"] == pytest.approx(expected_b)
    assert scores["C"] == pytest.approx(expected_c)


def test_rrf_empty_rankings():

    results = reciprocal_rank_fusion(
        [[], []],
        k=60
    )

    assert results == []


def test_rrf_invalid_k():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [["A", "B"]],
            k=0
        )
