"""Optional, fail-closed semantic fallback for authorized knowledge answers."""

import logging
from collections.abc import Callable

import httpx

from app.api.documents import DocumentRepository, SearchHit
from app.api.gpt_answers import QuoteSelector, validate_selection
from app.api.hybrid_evidence import resolve_gated_candidates
from app.security.policy import Subject
from app.workflow.graph import Evidence


logger = logging.getLogger(__name__)


class HybridCandidateClient:
    def __init__(self, url: str, *, timeout: float = 2.5):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def search(self, subject: Subject, question: str, area: str | None,
               document_ids: list[str] | None = None) -> list[dict]:
        payload = {"user_id": subject.user_id, "org_id": subject.org_id,
                   "department_ids": sorted(subject.department_ids),
                   "clearance": int(subject.clearance), "role": subject.role.value,
                   "active": subject.active, "question": question, "area": area}
        if document_ids is not None:
            payload["document_ids"] = document_ids
        response = httpx.post(self.url + "/candidates", json=payload, timeout=self.timeout)
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict) or not isinstance(value.get("candidates"), list):
            raise ValueError("Invalid hybrid candidate response")
        return value["candidates"][:50 if document_ids else 12]


def scoped_hybrid_hits(documents: DocumentRepository, subject: Subject, question: str,
                       document_ids: list[str], client: HybridCandidateClient) -> list[SearchHit]:
    """Search only selected documents, then verify every hit against the source ACL/version."""
    if not document_ids or len(document_ids) > 10 or len(set(document_ids)) != len(document_ids):
        return []
    try:
        candidates = client.search(subject, question, None, document_ids)
        results = []
        per_document: dict[str, int] = {}
        for candidate in candidates:
            if candidate.get("document_id") not in document_ids:
                continue
            distance = candidate.get("vector_distance")
            lexical = candidate.get("lexical_score")
            if ((not isinstance(distance, (int, float)) or distance > 0.6)
                    and (not isinstance(lexical, (int, float)) or lexical <= 0.08)):
                continue
            hit = documents.resolve_search_candidate(
                subject, segment_id=candidate.get("segment_id"),
                document_id=candidate.get("document_id"), version=candidate.get("version"),
                text=candidate.get("body"))
            if hit is not None:
                document_id = hit.document.document_id
                if per_document.get(document_id, 0) < 3:
                    results.append(hit)
                    per_document[document_id] = per_document.get(document_id, 0) + 1
        return results
    except Exception as exc:
        logger.warning("Scoped hybrid retrieval unavailable error_type=%s", type(exc).__name__)
        return []


def supported_hybrid_quotes(documents: DocumentRepository, subject: Subject,
                            question: str, area: str | None,
                            client: HybridCandidateClient,
                            selector: QuoteSelector,
                            *, max_vector_distance: float = 0.2215,
                            before_return: Callable[[], None] | None = None
                            ) -> list[tuple[SearchHit, str]]:
    """A semantic hit is usable only after source recheck and verbatim quote selection.

    The quote selector may refuse all candidates. Model failures do not produce an
    answer. A second source check closes the revoke/version race during selection.
    """
    try:
        candidates = client.search(subject, question, area)
        hits = resolve_gated_candidates(documents, subject, candidates,
                                        max_vector_distance=max_vector_distance,
                                        area=area, limit=3)
        hits = [hit for hit in hits if documents.model_use_allowed(
            subject, hit.document.document_id, hit.document.version)]
        if not hits:
            return []
        evidence = [Evidence(document_id=hit.document.document_id,
                             version_id=hit.document.version, location=hit.location,
                             text=hit.text) for hit in hits]
        if not all(documents.model_use_allowed(subject, item.document_id, item.version_id)
                   for item in evidence):
            return []
        selected = validate_selection(selector.select(question, evidence), evidence)
        if before_return is not None:
            before_return()
        result = []
        for item, quote in selected:
            # Recheck the exact segment, not only the document version.
            with documents._lock:
                row = documents._db.execute(
                    "SELECT segment_id FROM document_segments WHERE document_id = ? AND location = ? AND text = ?",
                    (item.document_id, item.location, item.text)).fetchone()
            if row is None:
                continue
            current = documents.resolve_search_candidate(
                subject, segment_id=row[0], document_id=item.document_id,
                version=item.version_id, text=item.text, area=area)
            if (current is not None and quote in current.text
                    and documents.model_use_allowed(subject, item.document_id, item.version_id)):
                result.append((current, quote))
        return result
    except Exception as exc:
        logger.warning("Hybrid fallback unavailable error_type=%s", type(exc).__name__)
        return []
