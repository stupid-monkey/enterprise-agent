"""Small, server-scoped tool registry for authenticated agent tasks.

The model selects an operation and arguments. The server owns source IDs, the
target file, authorization, persistence and the review/confirmation boundary.
"""

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from threading import Event, Thread
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.react import OpenAIReactModel, ReactLimits, ReactModel, ReactToolScope, run_react
from app.agent.tool_contracts import (CalculateArguments, SearchArguments,
                                      safe_tool_label, search_authorized)
from app.api.artifacts import (ArtifactRepository, CompositionConflict,
                               SourceVersionChanged)
from app.api.collaboration import CollaborationInvalid, CollaborationModel
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.compound_tasks import _request_lock, compose_and_collaborate
from app.api.content import search_terms
from app.api.documents import DocumentRepository
from app.api.prompt_boundary import safe_evidence_text
from app.security.policy import ResourceAction, Subject
from app.tools.calculator import calculator


class DraftArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["docx", "pptx"] = Field(description="Requested deliverable format")
    title: str = Field(min_length=1, max_length=120,
                       description="Short title of the reviewable draft")
    goal: str = Field(min_length=1, max_length=500,
                      description="User's purpose for this document or slide deck")
    headings: list[str] = Field(min_length=1, max_length=10,
                                description="Ordered section or slide titles, each at most 100 characters")
    theme: Literal["brief", "strategy"] = Field(
        default="brief", description="Visual theme; DOCX supports brief only")


class EditArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    instruction: str = Field(min_length=2, max_length=1000,
                             description="Requested change to the server-selected file")


TOOL_ARGUMENTS = {
    "search_knowledge": SearchArguments,
    "calculate": CalculateArguments,
    "create_artifact_draft": DraftArguments,
    "propose_file_edit": EditArguments,
}
TOOL_DESCRIPTIONS = {
    "search_knowledge": "Search current authorized enterprise documents, or the selected draft itself, and return short cited excerpts. Read only.",
    "calculate": "Perform one finite add, subtract, multiply or divide operation. No document access.",
    "create_artifact_draft": "Create a reviewable DOCX or PPTX draft from the documents selected by the user; never confirm or publish it.",
    "propose_file_edit": "Propose a change to the file selected by the user; applying the change requires separate confirmation.",
}


@dataclass(frozen=True)
class ToolScope:
    document_ids: tuple[str, ...] = ()
    source_document_id: str | None = None
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        if (len(self.document_ids) > 10 or len(set(self.document_ids)) != len(self.document_ids)
                or any(not value or len(value) > 80 for value in self.document_ids)
                or (self.source_document_id is not None and self.artifact_id is not None)
                or (self.document_ids and (self.source_document_id or self.artifact_id))):
            raise ValueError("INVALID_TOOL_SCOPE")

    def allowed(self) -> tuple[str, ...]:
        tools = ["search_knowledge", "calculate"]
        if self.document_ids:
            tools.append("create_artifact_draft")
        if self.source_document_id or self.artifact_id:
            tools.append("propose_file_edit")
        return tuple(tools)


def tool_specs(scope: ToolScope) -> list[dict]:
    """Descriptions and complete JSON schemas shown to the routing model."""
    return [{"name": name, "description": TOOL_DESCRIPTIONS[name],
             "parameters": TOOL_ARGUMENTS[name].model_json_schema()}
            for name in scope.allowed()]


def _result(tool: str | None, status: str, *, data: dict | None = None,
            error_code: str | None = None, requires_confirmation: bool = False) -> dict:
    return {"tool": tool, "status": status, "data": data or {},
            "error_code": error_code, "requires_confirmation": requires_confirmation}


def _input_fingerprint(question: str, scope: ToolScope,
                       selection: dict | None, context: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(
        {"question": question.strip(), "documents": scope.document_ids,
         "source_document_id": scope.source_document_id, "artifact_id": scope.artifact_id,
         "selection": selection, "context": context},
        ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _search_selected_artifact(item: dict, query: str) -> list[dict]:
    if item["source_status"] != "current":
        return []
    terms = search_terms(query, question=True)
    candidates = []
    for index, section in enumerate(item["section_drafts"]):
        body = (section.get("ai_text") or section["text"] or "").strip()
        note = (section.get("manual_note") or "").strip()
        if note:
            body = f"{body}\n{note}".strip()
        body = safe_evidence_text(body).strip()
        heading = safe_tool_label(section["heading"])
        if not body:
            continue
        score = len(terms & search_terms(f"{heading} {body}"))
        candidates.append((score, index, heading, body))
    candidates.sort(key=lambda row: (-row[0], row[1]))
    if terms and candidates and candidates[0][0] == 0:
        return []
    return [{"resource_type": "artifact", "artifact_id": item["id"],
             "title": safe_tool_label(item["title"]), "version": item["draft_token"],
             "location": heading, "excerpt": body[:450]}
            for _, _, heading, body in candidates[:5]]


def propose_selected_file_edit(subject: Subject, scope: ToolScope,
                               documents: DocumentRepository,
                               artifacts: ArtifactRepository,
                               instruction: str, model: CollaborationModel, *,
                               request_id: str | None = None,
                               input_hash: str | None = None) -> dict | None:
    """Create one reviewable proposal for the server-selected source or draft.

    Both the chat edit path and model-routed tool use this executor. A copied
    source is discarded if the proposal cannot be persisted.
    """
    if not (scope.source_document_id or scope.artifact_id):
        raise ValueError("INVALID_EDIT_TARGET")
    args = EditArguments.model_validate({"instruction": instruction})
    copy_id = None
    proposal = None
    try:
        target_id = scope.artifact_id
        if scope.source_document_id:
            copy = artifacts.create_editable_copy(subject, scope.source_document_id,
                                                  documents)
            if copy is None:
                return None
            target_id = copy_id = copy["id"]
        proposal = artifacts.propose_edit(
            subject, target_id, documents, args.instruction, model,
            tool_request_id=request_id, tool_input_hash=input_hash)
        return proposal
    finally:
        if copy_id and proposal is None:
            artifacts.discard_editable_copy(subject, copy_id)


def create_answer_document_draft(subject: Subject, documents: DocumentRepository,
                                 artifacts: ArtifactRepository,
                                 runs: CollaborationRunRepository,
                                 model: CollaborationModel, *, question: str,
                                 request_id: str, source_hints: list[dict] | None,
                                 answer_reference: str | None,
                                 presentation_style: str | None,
                                 enable_agentic_research: bool = False,
                                 research_model=None) -> dict:
    """Run the document tool from a saved answer or a question.

    Source hints come only from a server-verified conversation turn. The
    existing planner keeps its version checks, recovery and idempotency.
    """
    compound = compose_and_collaborate(
        subject, documents, artifacts, runs, model, question=question,
        request_id=request_id, presentation_style=presentation_style,
        source_hints=source_hints, answer_reference=answer_reference,
        enable_agentic_research=enable_agentic_research,
        research_model=research_model)
    return _result(
        "create_artifact_draft",
        "completed" if compound["status"] == "completed" else "partial",
        data={"compound": compound},
        error_code=("COLLABORATION_RUN_FAILED" if compound["status"] == "failed" else None),
        requires_confirmation=compound["artifact"]["status"] == "pending")


def run_knowledge_tool_loop(question: str, subject: Subject,
                            documents: DocumentRepository,
                            model: ReactModel | None, *, area: str | None = None,
                            limits: ReactLimits | None = None) -> dict:
    """Use the registered read-only search capability in bounded ReAct chat."""
    scope = ReactToolScope(allowed_tools=frozenset({"search"}))
    agent_model = model or OpenAIReactModel(allowed_tools=scope.allowed_tools)
    return run_react(question, subject, documents, agent_model, area=area,
                     limits=limits or ReactLimits(max_elapsed_seconds=30.0),
                     tool_scope=scope)


def run_tool_task(question: str, scope: ToolScope, subject: Subject,
                  documents: DocumentRepository, artifacts: ArtifactRepository,
                  runs: CollaborationRunRepository, model: CollaborationModel,
                  request_id: str, *, photo_provider=None,
                  selection: dict | None = None,
                  fingerprint_selection: bool = True,
                  fingerprint_context: dict | None = None) -> dict:
    """Choose one tool, validate all arguments and execute within server scope."""
    key = (id(artifacts), subject.org_id, subject.user_id, "tool:" + request_id)
    with _request_lock(key):
        if not (scope.document_ids or scope.source_document_id or scope.artifact_id):
            return _run_tool_task_locked(
                question, scope, subject, documents, artifacts, runs, model,
                request_id, photo_provider=photo_provider, selection=selection,
                fingerprint_selection=fingerprint_selection,
                fingerprint_context=fingerprint_context)
        if not 2 <= len(question.strip()) <= 1000 or not 8 <= len(request_id) <= 80:
            return _result(None, "failed", error_code="INVALID_TASK")
        for document_id in (*scope.document_ids,
                            *((scope.source_document_id,) if scope.source_document_id else ())):
            if documents.text_for(subject, document_id, ResourceAction.USE_FOR_GENERATION) is None:
                return _result(None, "failed", error_code="SOURCE_NOT_ALLOWED")
        if scope.artifact_id and artifacts.get(subject, scope.artifact_id, documents) is None:
            return _result(None, "failed", error_code="TARGET_NOT_ALLOWED")
        fingerprint = _input_fingerprint(question, scope, selection if fingerprint_selection else None,
                                         fingerprint_context)
        state, lease_token = artifacts.claim_tool_request(subject, request_id, fingerprint)
        if state == "conflict":
            return _result(None, "failed", error_code="REQUEST_ID_CONFLICT")
        if state == "in_progress":
            return _result(None, "in_progress")
        if state == "complete":
            return _run_tool_task_locked(
                question, scope, subject, documents, artifacts, runs, model,
                request_id, photo_provider=photo_provider, selection=selection,
                replay_only=True, fingerprint_selection=fingerprint_selection,
                fingerprint_context=fingerprint_context)
        stop = Event()

        def renew() -> None:
            while not stop.wait(10):
                try:
                    if not artifacts.renew_tool_request(subject, request_id, lease_token):
                        return
                except sqlite3.Error:
                    continue

        heartbeat = Thread(target=renew, daemon=True)
        heartbeat.start()
        try:
            result = _run_tool_task_locked(
                question, scope, subject, documents, artifacts, runs, model,
                request_id, photo_provider=photo_provider, selection=selection,
                fingerprint_selection=fingerprint_selection,
                fingerprint_context=fingerprint_context)
            durable = (result["tool"] == "create_artifact_draft"
                       and bool(result["data"].get("artifact_id"))) or (
                           result["tool"] == "propose_file_edit"
                           and bool(result["data"].get("proposal")))
            if durable:
                artifacts.finish_tool_request(subject, request_id, lease_token)
            else:
                artifacts.release_tool_request(subject, request_id, lease_token)
            return result
        except Exception:
            artifacts.release_tool_request(subject, request_id, lease_token)
            raise
        finally:
            stop.set()
            heartbeat.join(timeout=2)


def _run_tool_task_locked(question: str, scope: ToolScope, subject: Subject,
                          documents: DocumentRepository, artifacts: ArtifactRepository,
                          runs: CollaborationRunRepository, model: CollaborationModel,
                          request_id: str, *, photo_provider=None,
                          selection: dict | None = None,
                          replay_only: bool = False,
                          fingerprint_selection: bool = True,
                          fingerprint_context: dict | None = None) -> dict:
    if not 2 <= len(question.strip()) <= 1000 or not 8 <= len(request_id) <= 80:
        return _result(None, "failed", error_code="INVALID_TASK")
    for document_id in (*scope.document_ids,
                        *((scope.source_document_id,) if scope.source_document_id else ())):
        if documents.text_for(subject, document_id, ResourceAction.USE_FOR_GENERATION) is None:
            return _result(None, "failed", error_code="SOURCE_NOT_ALLOWED")
    if scope.artifact_id and artifacts.get(subject, scope.artifact_id, documents) is None:
        return _result(None, "failed", error_code="TARGET_NOT_ALLOWED")
    fingerprint = _input_fingerprint(question, scope, selection if fingerprint_selection else None,
                                     fingerprint_context)
    try:
        previous = artifacts.composed_for(
            subject, documents, question=question, request_id="tool:" + request_id,
            input_hash=fingerprint)
    except CompositionConflict:
        return _result(None, "failed", error_code="REQUEST_ID_CONFLICT")
    except SourceVersionChanged:
        return _result(None, "failed", error_code="SOURCE_VERSION_CHANGED")
    if previous is not None:
        visuals = None
        if previous["kind"] == "pptx" and previous["collaboration_trace"]:
            if not previous["slide_visuals"]:
                try:
                    previous = artifacts.generate_slide_visuals(
                        subject, previous["id"], documents, previous["draft_token"], photo_provider)
                except Exception:
                    visuals = "unavailable"
            if visuals is None:
                visuals = "ready" if previous["slide_visuals"] else "unavailable"
        return _result("create_artifact_draft",
                       "completed" if previous["collaboration_trace"] else "partial",
                       data={"artifact_id": previous["id"], "kind": previous["kind"],
                             "replayed": True, "visuals": visuals}, requires_confirmation=True)
    try:
        prior_edit = artifacts.tool_edit_proposal(
            subject, request_id, fingerprint, documents)
    except CompositionConflict:
        return _result(None, "failed", error_code="REQUEST_ID_CONFLICT")
    if prior_edit is not None:
        return _result("propose_file_edit", "completed",
                       data={"proposal": prior_edit, "replayed": True},
                       requires_confirmation=prior_edit["status"] == "pending")
    if replay_only:
        return _result(None, "failed", error_code="TOOL_REQUEST_UNAVAILABLE")
    if selection is None:
        payload = {"question": question.strip(), "allowed_tools": tool_specs(scope)}
        try:
            choice = model.complete("tool_router", payload)
        except CollaborationInvalid:
            return _result(None, "failed", error_code="MODEL_OUTPUT_INVALID")
        except Exception:
            return _result(None, "failed", error_code="MODEL_UNAVAILABLE")
    else:
        choice = selection
    if not isinstance(choice, dict) or set(choice) != {"tool", "arguments"}:
        return _result(None, "failed", error_code="INVALID_TOOL_CHOICE")
    name = choice["tool"]
    if not isinstance(name, str) or name not in scope.allowed():
        return _result(None, "failed", error_code="TOOL_NOT_ALLOWED")
    try:
        args = TOOL_ARGUMENTS[name].model_validate(choice["arguments"])
    except ValidationError:
        return _result(name, "failed", error_code="INVALID_TOOL_ARGUMENTS")
    if name == "search_knowledge":
        # A selected edit target is also a read boundary. Never widen a
        # selected-file question to the entire organization corpus.
        selected_ids = set(scope.document_ids)
        if scope.source_document_id:
            selected_ids.add(scope.source_document_id)
        if scope.artifact_id:
            current_target = artifacts.get(subject, scope.artifact_id, documents)
            if current_target is None:
                return _result(name, "failed", error_code="TARGET_NOT_ALLOWED")
            if current_target["source_status"] != "current":
                return _result(name, "failed", error_code="SOURCE_VERSION_CHANGED")
            evidence = _search_selected_artifact(current_target, args.query)
            return _result(name, "completed" if evidence else "no_evidence",
                           data={"evidence": evidence})
        evidence = search_authorized(
            args.query, subject, documents, limit=5,
            document_ids=frozenset(selected_ids) if selected_ids else None)
        evidence = [{key: value for key, value in entry.items() if key != "text"}
                    | {"resource_type": "document", "excerpt": entry["text"]}
                    for entry in evidence]
        return _result(name, "completed" if evidence else "no_evidence",
                       data={"evidence": evidence})
    if name == "calculate":
        try:
            value = calculator(args.a, args.b, args.operation)
            if not math.isfinite(value):
                raise ValueError("NON_FINITE_RESULT")
        except (ValueError, OverflowError, ZeroDivisionError):
            return _result(name, "failed", error_code="INVALID_CALCULATION")
        return _result(name, "completed", data={"value": value})
    if name == "propose_file_edit":
        if args.instruction.strip() != question.strip():
            return _result(name, "failed", error_code="INSTRUCTION_MISMATCH")
        try:
            proposal = propose_selected_file_edit(
                subject, scope, documents, artifacts, args.instruction, model,
                request_id=request_id, input_hash=fingerprint)
            if proposal is None:
                return _result(name, "failed", error_code="TARGET_NOT_ALLOWED")
            return _result(name, "completed", data={"proposal": proposal},
                           requires_confirmation=True)
        except sqlite3.IntegrityError:
            # Another API instance may have persisted the same request first.
            try:
                prior = artifacts.tool_edit_proposal(subject, request_id, fingerprint, documents)
            except CompositionConflict:
                return _result(name, "failed", error_code="REQUEST_ID_CONFLICT")
            if prior is not None:
                return _result(name, "completed",
                               data={"proposal": prior, "replayed": True},
                               requires_confirmation=prior["status"] == "pending")
            return _result(name, "failed", error_code="TOOL_EXECUTION_FAILED")
        except Exception as exc:
            return _result(name, "failed", error_code=_business_error(exc))
    if args.kind == "docx" and args.theme != "brief":
        return _result(name, "failed", error_code="INVALID_ARTIFACT_THEME")
    if (("ppt" in question.lower() or "幻灯片" in question)
            and args.kind != "pptx"):
        return _result(name, "failed", error_code="ARTIFACT_KIND_MISMATCH")
    if (("docx" in question.lower() or "word" in question.lower() or "文档" in question)
            and "ppt" not in question.lower() and "幻灯片" not in question
            and args.kind != "docx"):
        return _result(name, "failed", error_code="ARTIFACT_KIND_MISMATCH")
    if (not args.title.strip() or not args.goal.strip()
            or any((ord(char) < 32 and char not in "\n\t") or ord(char) == 127
                   for char in args.title + args.goal)):
        return _result(name, "failed", error_code="INVALID_ARTIFACT_METADATA")
    if (len(set(args.headings)) != len(args.headings)
            or any(not heading.strip() or len(heading) > 100 for heading in args.headings)):
        return _result(name, "failed", error_code="INVALID_ARTIFACT_OUTLINE")
    try:
        item = artifacts.create(subject, documents, kind=args.kind, title=args.title,
                                goal=args.goal, source_ids=list(scope.document_ids),
                                outline=args.headings, theme=args.theme,
                                composition_request_id="tool:" + request_id,
                                composition_input_hash=fingerprint,
                                composition_plan={"focus": args.headings,
                                                  "candidate_count": len(scope.document_ids),
                                                  "elapsed_ms": 0})
        if item is None:
            return _result(name, "failed", error_code="SOURCE_NOT_ALLOWED")
        try:
            item = runs.execute(subject, item["id"], artifacts, documents, model,
                                item["draft_token"], request_id,
                                enable_agentic_research=False)
        except Exception as exc:
            return _result(name, "partial", data={"artifact_id": item["id"]},
                           error_code=_business_error(exc), requires_confirmation=True)
        if args.kind == "pptx":
            try:
                item = artifacts.generate_slide_visuals(
                    subject, item["id"], documents, item["draft_token"], photo_provider)
            except Exception:
                return _result(name, "completed", data={"artifact_id": item["id"],
                                                        "kind": args.kind, "visuals": "unavailable"},
                               requires_confirmation=True)
        return _result(name, "completed", data={"artifact_id": item["id"],
                                                "kind": args.kind, "visuals": "ready" if args.kind == "pptx" else None},
                       requires_confirmation=True)
    except sqlite3.IntegrityError:
        try:
            concurrent = artifacts.composed_for(
                subject, documents, question=question,
                request_id="tool:" + request_id, input_hash=fingerprint)
        except CompositionConflict:
            return _result(name, "failed", error_code="REQUEST_ID_CONFLICT")
        except SourceVersionChanged:
            return _result(name, "failed", error_code="SOURCE_VERSION_CHANGED")
        if concurrent is not None:
            return _result(name,
                           "completed" if concurrent["collaboration_trace"] else "partial",
                           data={"artifact_id": concurrent["id"], "kind": concurrent["kind"],
                                 "replayed": True}, requires_confirmation=True)
        return _result(name, "failed", error_code="TOOL_EXECUTION_FAILED")
    except Exception as exc:
        return _result(name, "failed", error_code=_business_error(exc))


def _business_error(error: Exception) -> str:
    return {"SourceVersionChanged": "SOURCE_VERSION_CHANGED",
            "DraftChanged": "DRAFT_CHANGED", "InvalidEdit": "INVALID_EDIT",
            "EditSourceTooLarge": "EDIT_SOURCE_TOO_LARGE",
            "CompositionNoEvidence": "COMPOSITION_NO_EVIDENCE"}.get(
                type(error).__name__, "TOOL_EXECUTION_FAILED")
