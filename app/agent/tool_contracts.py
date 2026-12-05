"""Reusable, strict input contracts for the small agent tool catalog."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.api.content import search_terms
from app.api.documents import DocumentRepository
from app.api.prompt_boundary import evidence_lines, safe_evidence_text
from app.security.policy import ResourceAction, Subject


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=2, max_length=200,
                       description="Short query about authorized enterprise documents")


class CalculateArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    a: float = Field(ge=-1_000_000_000, le=1_000_000_000, allow_inf_nan=False,
                     description="First finite operand")
    b: float = Field(ge=-1_000_000_000, le=1_000_000_000, allow_inf_nan=False,
                     description="Second finite operand; must be nonzero for divide")
    operation: Literal["add", "subtract", "multiply", "divide"] = Field(
        description="Arithmetic operation applied to a and b in that order")


def safe_tool_label(value: str) -> str:
    """Keep a harmless title line when an injected line invalidates the full label."""
    clean = safe_evidence_text(value).strip()
    if clean:
        return clean
    return next((clean for line in value.splitlines()
                 if (clean := safe_evidence_text(line).strip())), "")


def search_authorized(query: str, subject: Subject,
                      documents: DocumentRepository, *, area: str | None = None,
                      limit: int = 3,
                      document_ids: frozenset[str] | None = None) -> list[dict]:
    """Return current authorized snippets for both one-shot and ReAct search."""
    SearchArguments.model_validate({"query": query})
    hits = documents.search_visible(subject, query, area=area, limit=limit,
                                    document_ids=document_ids)
    evidence = []
    for hit in hits:
        current = documents.text_for(subject, hit.document.document_id,
                                     ResourceAction.USE_FOR_GENERATION)
        if current is None or current[0].version != hit.document.version:
            continue
        safe_text = safe_evidence_text(hit.text)
        safe_lines = evidence_lines(safe_text)
        if not safe_lines:
            continue
        evidence.append({"document_id": hit.document.document_id,
                         "title": safe_tool_label(hit.document.title),
                         "version": hit.document.version,
                         "location": hit.location, "text": safe_text[:450]})
    return evidence
