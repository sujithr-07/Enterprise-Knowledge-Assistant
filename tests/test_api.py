import pytest
from fastapi.testclient import TestClient

from src.api import app, get_llm, get_search_service
from src.llm import LLMError, LLMTimeoutError


@pytest.fixture(autouse=True)
def set_test_api_key(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_API_KEY", "test-api-key")


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class FakeSearch:
    def __init__(self, results):
        self.results = results

    def retrieve(self, query):
        return self.results


class RecordingLLM:
    def __init__(self, answer="", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def generate_answer(self, question, sources):
        self.calls.append((question, sources))
        if self.error:
            raise self.error
        return self.answer


def sample_results():
    return [
        {
            "chunk_id": "chunk-1",
            "text": "Employees receive 20 days of annual leave per calendar year.",
            "metadata": {
                "filename": "leave_policy.pdf",
                "source": "pdf/leave_policy.pdf",
                "page": 4,
            },
            "reranker_score": 2.0,
        }
    ]


def override_services(search, llm):
    app.dependency_overrides[get_search_service] = lambda: search
    app.dependency_overrides[get_llm] = lambda: llm


HEADERS = {"X-API-Key": "test-api-key"}


def test_health_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_requires_api_key(client):
    override_services(FakeSearch(sample_results()), RecordingLLM("unused"))

    response = client.post(
        "/ask",
        json={"question": "How much leave do employees get?"},
    )

    assert response.status_code == 401
    assert "API key" in response.json()["detail"]


def test_ask_returns_answer_sources_and_confidence(client):
    llm = RecordingLLM(
        "Employees receive 20 days of leave [leave_policy.pdf, p.4]."
    )
    override_services(FakeSearch(sample_results()), llm)

    response = client.post(
        "/ask",
        json={"question": "How much leave do employees get?"},
        headers=HEADERS,
    )

    assert response.status_code == 200
    body = response.json()

    assert body["answer"] == (
        "Employees receive 20 days of leave [leave_policy.pdf, p.4]."
    )
    assert body["sources"][0]["file"] == "leave_policy.pdf"
    assert body["sources"][0]["page"] == 4
    assert body["sources"][0]["snippet"]
    assert body["sources"][0]["location"] == "p.4"
    assert 0.0 < body["confidence"] <= 1.0
    assert llm.calls


def test_ask_repairs_invalid_or_missing_citations(client):
    llm = RecordingLLM(
        "Employees receive 20 days [not_a_real_source.pdf, p.99]."
    )
    override_services(FakeSearch(sample_results()), llm)

    response = client.post(
        "/ask",
        json={"question": "How much leave do employees get?"},
        headers=HEADERS,
    )

    assert response.status_code == 200
    answer = response.json()["answer"]

    assert "not_a_real_source" not in answer
    assert "[leave_policy.pdf, p.4]" in answer


def test_ask_no_results(client):
    override_services(FakeSearch([]), RecordingLLM("unused"))

    response = client.post(
        "/ask",
        json={"question": "What is the reimbursement policy?"},
        headers=HEADERS,
    )

    assert response.status_code == 404
    assert "No relevant documents" in response.json()["detail"]


@pytest.mark.parametrize(
    "error, expected_fragment",
    [
        (LLMError("provider down"), "failed"),
        (LLMTimeoutError("request timed out"), "timed out"),
    ],
)
def test_ask_llm_failures_return_fallback(client, error, expected_fragment):
    override_services(FakeSearch(sample_results()), RecordingLLM(error=error))

    response = client.post(
        "/ask",
        json={"question": "How much leave do employees get?"},
        headers=HEADERS,
    )

    assert response.status_code == 200
    body = response.json()

    assert expected_fragment in body["answer"].lower()
    assert body["confidence"] == 0.0
    assert body["sources"]