from __future__ import annotations

import os
import secrets
from typing import Any, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.citations import (
    FALLBACK_MESSAGE,
    build_citation_source,
    confidence_from_results,
    enforce_citations,
)
from src.llm import LLMClient, LLMError, LLMTimeoutError

app = FastAPI(
    title="Knowledge Assistant API",
    version="1.0.0",
    description="Hybrid retrieval + reranking knowledge assistant with citations.",
)

LLM_FAILURE_FALLBACK = (
    "I couldn't generate an answer because the language model failed. "
    "Please try again."
)

LLM_TIMEOUT_FALLBACK = (
    "I couldn't generate an answer because the language model timed out. "
    "Please try again."
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class SourceOut(BaseModel):
    file: str
    page: Optional[int] = None
    snippet: str
    location: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceOut]
    confidence: float = Field(ge=0.0, le=1.0)


_search_service: Any = None
_llm_client: Optional[LLMClient] = None


def get_search_service() -> Any:
    global _search_service

    if _search_service is None:
        index_path = os.getenv("INDEX_PATH", "index/chunks.jsonl")
        try:
            from src.search import HybridSearch

            _search_service = HybridSearch(index_path=index_path)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Knowledge index not found. Run ingestion first.",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Knowledge index is not ready: {exc}",
            ) from exc

    return _search_service


def get_llm() -> LLMClient:
    global _llm_client

    if _llm_client is None:
        _llm_client = LLMClient()

    return _llm_client


def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    expected = os.getenv("KNOWLEDGE_API_KEY", "dev-api-key")

    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
        )


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Knowledge Assistant</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; }
    textarea { width: 100%; box-sizing: border-box; }
    pre { background: #f5f5f5; padding: 1rem; overflow: auto; }
    .row { margin: 0.75rem 0; }
  </style>
</head>
<body>
  <h1>Knowledge Assistant</h1>
  <p>Swagger demo: <a href="/docs">/docs</a></p>

  <div class="row">
    <label>API key: <input id="key" value="dev-api-key" size="40" /></label>
  </div>

  <div class="row">
    <textarea id="question" rows="3">What is the leave policy?</textarea>
  </div>

  <button onclick="ask()">Ask</button>
  <pre id="out"></pre>

  <script>
    async function ask() {
      const key = document.getElementById('key').value;
      const question = document.getElementById('question').value;
      const out = document.getElementById('out');

      out.textContent = 'Loading...';

      try {
        const response = await fetch('/ask', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-API-Key': key
          },
          body: JSON.stringify({ question })
        });

        const data = await response.json();
        out.textContent = JSON.stringify(data, null, 2);
      } catch (error) {
        out.textContent = String(error);
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    _: None = Depends(require_api_key),
    search: Any = Depends(get_search_service),
    llm: LLMClient = Depends(get_llm),
) -> AskResponse:
    try:
        results = search.retrieve(request.question)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Knowledge index not found. Run ingestion first.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed: {exc}",
        ) from exc

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found for this question.",
        )

    citation_sources = [
        build_citation_source(document)
        for document in results
    ]

    sources_out = [
        SourceOut(
            file=source.file,
            page=source.page,
            snippet=source.snippet,
            location=source.location,
        )
        for source in citation_sources
    ]

    try:
        raw_answer = llm.generate_answer(request.question, citation_sources)
    except LLMTimeoutError:
        return AskResponse(
            answer=LLM_TIMEOUT_FALLBACK,
            sources=sources_out,
            confidence=0.0,
        )
    except LLMError:
        return AskResponse(
            answer=LLM_FAILURE_FALLBACK,
            sources=sources_out,
            confidence=0.0,
        )

    answer = enforce_citations(raw_answer, citation_sources)

    if answer == FALLBACK_MESSAGE:
        return AskResponse(
            answer=answer,
            sources=sources_out,
            confidence=0.0,
        )

    return AskResponse(
        answer=answer,
        sources=sources_out,
        confidence=confidence_from_results(results),
    )