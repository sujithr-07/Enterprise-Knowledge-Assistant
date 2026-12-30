from __future__ import annotations

import os
from typing import Optional, Sequence

import httpx
from dotenv import load_dotenv

from src.citations import CitationSource

load_dotenv()  # reads .env into os.environ


class LLMError(RuntimeError):
    """Generic LLM failure."""


class LLMTimeoutError(LLMError):
    """LLM request timed out."""


class LLMUnavailableError(LLMError):
    """LLM credentials or configuration are missing."""


SYSTEM_PROMPT = """You are a knowledge assistant. Answer the user's question using ONLY the provided sources.

Rules:
- Every factual claim must end with an inline citation in one of these forms:
  [filename.pdf, p.4]
  [filename.docx, para.12]
  [filename.csv, row.7]
  [filename.docx, tbl.2, row.3]
- Use only filenames and locations that appear in the provided sources.
- Do not invent sources or page numbers.
- If the sources do not contain enough information, say that you do not have enough information.
- Keep the answer concise and grounded in the sources.
"""


def build_user_prompt(question: str, sources: Sequence[CitationSource]) -> str:
    blocks = []
    for index, source in enumerate(sources, start=1):
        blocks.append(
            f"Source {index}: {source.file} ({source.location})\n"
            f"{source.text[:2000]}"
        )

    source_text = "\n\n".join(blocks)
    return f"Question: {question}\n\nSources:\n{source_text}"


class LLMClient:
    """Groq OpenAI-compatible chat-completions client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.base_url = (
            base_url
            or os.getenv("GROQ_BASE_URL")
            or "https://api.groq.com/openai/v1"
        ).rstrip("/")
        self.model = (
            model
            or os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-20b"
        )

        if timeout is None:
            timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
        self.timeout = timeout

    def generate_answer(
        self,
        question: str,
        sources: Sequence[CitationSource],
    ) -> str:
        if not self.api_key:
            raise LLMUnavailableError(
                "GROQ_API_KEY is not configured. Add it to your .env file."
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, sources)},
            ],
            "temperature": 0.0,
            "max_tokens": 600,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("The Groq request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"The Groq request failed: {exc}") from exc

        if response.status_code >= 400:
            raise LLMError(
                f"Groq returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("Groq returned an unexpected response") from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("Groq returned an empty answer")

        return content.strip()