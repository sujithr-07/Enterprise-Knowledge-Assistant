from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FALLBACK_MESSAGE = (
    "I couldn't find a reliable answer in the indexed documents. "
    "Please try rephrasing your question."
)


@dataclass(frozen=True)
class CitationSource:
    file: str
    page: Optional[int]
    snippet: str
    location: str
    text: str = ""


_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _norm_file(value: str) -> str:
    return Path(value.strip()).name.lower()


def _norm_location(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().lower())


def source_location(metadata: Dict[str, Any]) -> str:
    page = _as_int(metadata.get("page"))
    if page is not None:
        return f"p.{page}"

    table = _as_int(metadata.get("table"))
    row = _as_int(metadata.get("row"))
    if table is not None and row is not None:
        return f"tbl.{table}, row.{row}"

    paragraph = _as_int(metadata.get("paragraph"))
    if paragraph is not None:
        return f"para.{paragraph}"

    if row is not None:
        return f"row.{row}"

    chunk_index = _as_int(metadata.get("chunk_index"))
    if chunk_index is not None:
        return f"chunk.{chunk_index + 1}"

    return "p.1"


def build_citation_source(document: Dict[str, Any]) -> CitationSource:
    metadata = document.get("metadata") or {}

    filename = metadata.get("filename")
    source = metadata.get("source")
    file_name = str(filename or Path(str(source or "unknown")).name)

    page = _as_int(metadata.get("page"))
    location = source_location(metadata)
    text = str(document.get("text", ""))
    snippet = " ".join(text.split())[:280]

    return CitationSource(
        file=file_name,
        page=page,
        snippet=snippet,
        location=location,
        text=text,
    )


def citation_token(source: CitationSource) -> str:
    return f"[{source.file}, {source.location}]"


def _parse_citation(content: str) -> Optional[Tuple[str, str]]:
    if "," not in content:
        return None

    file_part, location_part = content.split(",", 1)
    file_part = file_part.strip()
    location_part = location_part.strip()

    if not file_part or not location_part:
        return None

    return _norm_file(file_part), _norm_location(location_part)


def validate_citations(
    answer: str,
    sources: Sequence[CitationSource],
) -> Tuple[List[re.Match], List[re.Match]]:
    allowed = {
        (_norm_file(source.file), _norm_location(source.location))
        for source in sources
    }

    valid: List[re.Match] = []
    invalid: List[re.Match] = []

    for match in _CITATION_RE.finditer(answer or ""):
        parsed = _parse_citation(match.group(1))
        if parsed is not None and parsed in allowed:
            valid.append(match)
        else:
            invalid.append(match)

    return valid, invalid


def enforce_citations(
    answer: str,
    sources: Sequence[CitationSource],
) -> str:
    if not answer or not answer.strip():
        return FALLBACK_MESSAGE

    valid, invalid = validate_citations(answer, sources)

    cleaned = answer
    for match in invalid:
        cleaned = cleaned.replace(match.group(0), "")

    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)

    if valid:
        return cleaned

    if not cleaned:
        return FALLBACK_MESSAGE

    if sources:
        return f"{cleaned} {citation_token(sources[0])}"

    return FALLBACK_MESSAGE


def confidence_from_results(results: Sequence[Dict[str, Any]]) -> float:
    if not results:
        return 0.0

    top = results[0]
    raw_score = top.get("reranker_score")

    if raw_score is not None:
        try:
            return round(1.0 / (1.0 + math.exp(-float(raw_score))), 4)
        except (TypeError, ValueError, OverflowError):
            pass

    # Rank-based fallback when reranker is disabled.
    return round(max(0.1, 0.75 - 0.05 * (len(results) - 1)), 4)