"""Authenticated document and presentation draft HTTP routes."""

from collections.abc import Callable
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.artifacts import (CompositionConflict, CompositionNoEvidence, DraftChanged,
                               EditSourceTooLarge, InvalidEdit, InvalidNote, InvalidReview,
                               ReviewRequired, SourceVersionChanged)
from app.api.collaboration import CollaborationInvalid, OpenAICollaborationModel
from app.api.knowledge_schemas import AnswerResponse
from app.agent.tool_registry import ToolScope, create_answer_document_draft, propose_selected_file_edit
from app.agent.reflection import OpenAIReflectionModel, ReflectionInvalid
from app.security.policy import Subject

class ArtifactEditRequest(BaseModel):
    artifact_id: str | None = Field(default=None, min_length=1, max_length=80)
    source_document_id: str | None = Field(default=None, min_length=1, max_length=80)
    instruction: str = Field(min_length=2, max_length=1000)
    conversation_id: str | None = None



class ArtifactRequest(BaseModel):
    kind: str
    title: str = Field(min_length=1, max_length=120)
    goal: str = Field(max_length=1000)
    source_ids: list[str] = Field(min_length=1, max_length=10)
    outline: list[str] = Field(min_length=1, max_length=10)
    theme: str = "brief"
    mode: str = "standard"


class SlideOutlineRequest(BaseModel):
    source_ids: list[str] = Field(min_length=1, max_length=10)
    count: int = Field(ge=1, le=10)


class ComposeFromQuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    request_id: str = Field(min_length=8, max_length=80)


class ComposeFromAnswerRequest(ComposeFromQuestionRequest):
    conversation_id: str | None = Field(default=None, min_length=1, max_length=80)
    turn_index: int | None = Field(default=None, ge=0, le=99)


class ConfirmRequest(BaseModel):
    outline: list[str] = Field(min_length=1, max_length=10)
    draft_token: str | None = Field(default=None, min_length=64, max_length=64)


class ComparisonReview(BaseModel):
    heading: str = Field(min_length=1, max_length=100)
    decision: Literal["aligned", "different", "unresolved"]
    note: str = Field(max_length=500)


class ReviewRequest(BaseModel):
    reviews: list[ComparisonReview] = Field(min_length=1, max_length=10)


class SectionNote(BaseModel):
    heading: str = Field(min_length=1, max_length=100)
    text: str = Field(max_length=1200)


class NotesRequest(BaseModel):
    draft_token: str = Field(min_length=64, max_length=64)
    notes: list[SectionNote] = Field(min_length=1, max_length=10)


class CollaborationRequest(BaseModel):
    draft_token: str = Field(min_length=64, max_length=64)
    request_id: str = Field(min_length=8, max_length=80)


class SlideVisualRequest(BaseModel):
    draft_token: str = Field(min_length=64, max_length=64)


class ReflectionRequest(BaseModel):
    draft_token: str = Field(min_length=64, max_length=64)
    request_id: str = Field(min_length=8, max_length=80)



class CollaborationRunResponse(BaseModel):
    id: str
    request_id: str
    draft_token: str
    status: str
    stage: str | None
    error_code: str | None
    trace: list[dict]
    attempts: int
    max_attempts: int
    can_retry: bool
    research_mode: bool = False


class CompoundTaskResponse(BaseModel):
    artifact: dict
    run: CollaborationRunResponse | None
    status: Literal["completed", "failed", "pending", "not_run"]




def register_artifact_routes(app: FastAPI, current_subject: Callable,
                             record_event: Callable, collaboration_runs_repository: Callable,
                             preferred_answer_style: Callable) -> Callable:
    """Install draft routes and return the edit handler reused by file chat."""
    @app.get("/api/v1/artifacts")
    def list_artifacts(request: Request, subject: Subject = Depends(current_subject)):
        return request.app.state.artifacts.list_for(subject, request.app.state.documents)

    @app.post("/api/v1/artifacts/slide-outline")
    def suggest_slide_outline(body: SlideOutlineRequest, request: Request,
                              subject: Subject = Depends(current_subject)):
        headings = request.app.state.artifacts.suggest_slide_outline(
            subject, request.app.state.documents, body.source_ids, body.count)
        if headings is None:
            raise HTTPException(status_code=403, detail="SOURCE_NOT_ALLOWED")
        if not headings:
            raise HTTPException(status_code=422, detail="NO_EVIDENCE")
        return {"outline": headings}

    @app.post("/api/v1/artifacts", status_code=201)
    def create_artifact(body: ArtifactRequest, request: Request, subject: Subject = Depends(current_subject)):
        if (body.kind not in ("docx", "pptx") or body.theme not in ("brief", "strategy")
                or body.mode not in ("standard", "comparison")
                or (body.mode == "comparison" and (body.kind != "docx" or len(body.source_ids) < 2))
                or (body.kind == "docx" and body.theme != "brief")
                or any(not heading.strip() or len(heading) > 100 for heading in body.outline)):
            raise HTTPException(status_code=422, detail="INVALID_ARTIFACT")
        item = request.app.state.artifacts.create(
            subject, request.app.state.documents, kind=body.kind, title=body.title,
            goal=body.goal, source_ids=body.source_ids, outline=body.outline, theme=body.theme,
            mode=body.mode,
        )
        if item is None:
            record_event(request, subject, "artifact.create", "artifact", "", "denied")
            raise HTTPException(status_code=403, detail="SOURCE_NOT_ALLOWED")
        record_event(request, subject, "artifact.create", "artifact", item["id"], "success")
        return item

    @app.post("/api/v1/artifacts/compose-run", response_model=CompoundTaskResponse)
    def compose_and_run_artifact(body: ComposeFromAnswerRequest, request: Request,
                                 subject: Subject = Depends(current_subject)):
        if not request.app.state.collaboration_enabled:
            raise HTTPException(status_code=503, detail="COLLABORATION_NOT_CONFIGURED")
        if (body.conversation_id is None) != (body.turn_index is None):
            raise HTTPException(status_code=422, detail="INVALID_ANSWER_REFERENCE")
        source_hints = None
        if body.conversation_id is not None:
            detail = request.app.state.conversations.get(
                subject, body.conversation_id, request.app.state.documents)
            if detail is None or body.turn_index >= len(detail["turns"]):
                raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
            turn = detail["turns"][body.turn_index]
            if turn["question"].strip() != body.question.strip():
                raise HTTPException(status_code=409, detail="COMPOSITION_REQUEST_CONFLICT")
            answer = turn["answer"]
            if answer["status"] != "evidence_ready" or not answer["citations"]:
                raise HTTPException(status_code=422, detail="COMPOSITION_NO_EVIDENCE")
            source_hints = [{key: citation[key] for key in ("document_id", "version", "location")}
                            for citation in answer["citations"][:6]]
        try:
            model = request.app.state.collaboration_model or OpenAICollaborationModel()
            execution = create_answer_document_draft(
                subject, request.app.state.documents, request.app.state.artifacts,
                collaboration_runs_repository(), model, question=body.question,
                request_id=body.request_id,
                presentation_style=preferred_answer_style(request, subject),
                source_hints=source_hints,
                enable_agentic_research=request.app.state.agentic_research_enabled,
                research_model=request.app.state.react_model,
                answer_reference=(f"{body.conversation_id}:{body.turn_index}"
                                  if body.conversation_id is not None else None))
            result = execution["data"]["compound"]
        except CompositionConflict as exc:
            raise HTTPException(status_code=409, detail="COMPOSITION_REQUEST_CONFLICT") from exc
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except CompositionNoEvidence as exc:
            raise HTTPException(status_code=422, detail="COMPOSITION_NO_EVIDENCE") from exc
        except CollaborationInvalid as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="MODEL_UNAVAILABLE") from exc
        record_event(request, subject, "artifact.compose_run", "artifact",
                     result["artifact"]["id"], "success")
        return result

    @app.post("/api/v1/artifacts/compose", status_code=201)
    def compose_artifact(body: ComposeFromQuestionRequest, request: Request,
                         subject: Subject = Depends(current_subject)):
        try:
            item = request.app.state.artifacts.create_from_question(
                subject, request.app.state.documents, question=body.question,
                request_id=body.request_id)
        except CompositionConflict as exc:
            record_event(request, subject, "artifact.compose", "artifact", "", "denied")
            raise HTTPException(status_code=409, detail="COMPOSITION_REQUEST_CONFLICT") from exc
        except SourceVersionChanged as exc:
            record_event(request, subject, "artifact.compose", "artifact", "", "denied")
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except CompositionNoEvidence as exc:
            record_event(request, subject, "artifact.compose", "artifact", "", "denied")
            raise HTTPException(status_code=422, detail="COMPOSITION_NO_EVIDENCE") from exc
        record_event(request, subject, "artifact.compose", "artifact", item["id"], "success")
        return item

    @app.get("/api/v1/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str, request: Request, subject: Subject = Depends(current_subject)):
        item = request.app.state.artifacts.get(subject, artifact_id, request.app.state.documents)
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        return item

    @app.post("/api/v1/conversations/artifact-edits")
    def propose_artifact_edit(body: ArtifactEditRequest, request: Request,
                              subject: Subject = Depends(current_subject)):
        if (body.artifact_id is None) == (body.source_document_id is None):
            raise HTTPException(status_code=422, detail="INVALID_EDIT_TARGET")
        if (body.conversation_id is not None and
                not request.app.state.conversations.owns(subject, body.conversation_id)):
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        if not request.app.state.collaboration_enabled:
            raise HTTPException(status_code=503, detail="COLLABORATION_NOT_CONFIGURED")
        try:
            model = request.app.state.collaboration_model or OpenAICollaborationModel()
            proposal = propose_selected_file_edit(
                subject, ToolScope(source_document_id=body.source_document_id,
                                   artifact_id=body.artifact_id),
                request.app.state.documents, request.app.state.artifacts,
                body.instruction, model)
        except HTTPException:
            raise
        except EditSourceTooLarge as exc:
            raise HTTPException(status_code=422, detail="EDIT_SOURCE_TOO_LARGE") from exc
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except InvalidEdit as exc:
            raise HTTPException(status_code=422, detail="INVALID_EDIT") from exc
        except CollaborationInvalid as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="MODEL_UNAVAILABLE") from exc
        if proposal is None:
            raise HTTPException(status_code=404, detail=(
                "DOCUMENT_NOT_FOUND" if body.source_document_id else "ARTIFACT_NOT_FOUND"))
        conversation_id = request.app.state.conversations.append(
            subject, body.conversation_id, body.instruction, "artifact_edit",
            {"proposal_id": proposal["id"], "status": "edit_proposed", "paragraphs": [],
             "citations": [], "target_document_id": body.source_document_id,
             "target_artifact_id": body.artifact_id})
        record_event(request, subject, "artifact.edit.propose", "artifact", proposal["artifact_id"], "success")
        return {"conversation_id": conversation_id, "proposal": proposal}

    @app.post("/api/v1/artifact-edit-proposals/{proposal_id}/confirm")
    def confirm_artifact_edit(proposal_id: str, request: Request,
                              subject: Subject = Depends(current_subject)):
        try:
            item = request.app.state.artifacts.apply_edit_proposal(subject, proposal_id, request.app.state.documents)
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        if item is None:
            raise HTTPException(status_code=404, detail="EDIT_PROPOSAL_NOT_FOUND")
        record_event(request, subject, "artifact.edit.confirm", "artifact", item["id"], "success")
        return item

    @app.post("/api/v1/artifacts/{artifact_id}/preview")
    def preview_artifact(artifact_id: str, body: ConfirmRequest, request: Request,
                         subject: Subject = Depends(current_subject)):
        if any(not heading.strip() or len(heading) > 100 for heading in body.outline):
            raise HTTPException(status_code=422, detail="INVALID_ARTIFACT")
        try:
            item = request.app.state.artifacts.preview(subject, artifact_id, request.app.state.documents, body.outline)
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        return item

    @app.post("/api/v1/artifacts/{artifact_id}/review")
    def review_artifact(artifact_id: str, body: ReviewRequest, request: Request,
                        subject: Subject = Depends(current_subject)):
        try:
            item = request.app.state.artifacts.review(
                subject, artifact_id, request.app.state.documents,
                [review.model_dump() for review in body.reviews],
            )
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except InvalidReview as exc:
            raise HTTPException(status_code=422, detail="INVALID_REVIEW") from exc
        if item is None:
            record_event(request, subject, "artifact.review", "artifact", artifact_id, "denied")
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.review", "artifact", artifact_id, "success")
        return item

    @app.post("/api/v1/artifacts/{artifact_id}/notes")
    def save_artifact_notes(artifact_id: str, body: NotesRequest, request: Request,
                            subject: Subject = Depends(current_subject)):
        try:
            item = request.app.state.artifacts.save_notes(
                subject, artifact_id, request.app.state.documents,
                [note.model_dump() for note in body.notes], body.draft_token,
            )
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except InvalidNote as exc:
            raise HTTPException(status_code=422, detail="INVALID_NOTE") from exc
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.notes", "artifact", artifact_id, "success")
        return item

    @app.post("/api/v1/artifacts/{artifact_id}/collaborate")
    def collaborate_artifact(artifact_id: str, body: CollaborationRequest, request: Request,
                             subject: Subject = Depends(current_subject)):
        item = request.app.state.artifacts.get(subject, artifact_id, request.app.state.documents)
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        if not request.app.state.collaboration_enabled:
            raise HTTPException(status_code=503, detail="COLLABORATION_NOT_CONFIGURED")
        try:
            model = request.app.state.collaboration_model or OpenAICollaborationModel()
            result = collaboration_runs_repository().execute(
                subject, artifact_id, request.app.state.artifacts, request.app.state.documents, model,
                body.draft_token, body.request_id, preferred_answer_style(request, subject),
                enable_agentic_research=request.app.state.agentic_research_enabled,
                research_model=request.app.state.react_model)
            if result is not None and request.app.state.auto_reflection_enabled:
                reflection_model = request.app.state.reflection_model or OpenAIReflectionModel()
                try:
                    reflected = request.app.state.artifacts.reflect(
                        subject, artifact_id, request.app.state.documents, reflection_model,
                        result["draft_token"], f"{body.request_id}:reflection",
                        presentation_style=preferred_answer_style(request, subject))
                    if reflected is not None:
                        result = reflected
                except ReflectionInvalid as exc:
                    # Keep the grounded AI draft available; the UI can retry reflection explicitly.
                    result = dict(result)
                    result["reflection_error"] = str(exc)
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except CollaborationInvalid as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="MODEL_UNAVAILABLE") from exc
        if result is None:
            record_event(request, subject, "artifact.collaborate", "artifact", artifact_id, "denied")
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.collaborate", "artifact", artifact_id, "success")
        return result

    @app.post("/api/v1/artifacts/{artifact_id}/slide-visuals")
    def generate_slide_visuals(artifact_id: str, body: SlideVisualRequest, request: Request,
                               subject: Subject = Depends(current_subject)):
        try:
            item = request.app.state.artifacts.generate_slide_visuals(
                subject, artifact_id, request.app.state.documents, body.draft_token,
                request.app.state.slide_photo_provider)
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.slide_visuals", "artifact", artifact_id, "success")
        return item

    @app.get("/api/v1/artifacts/{artifact_id}/slide-visuals/{page_index}/image")
    def get_slide_visual_image(artifact_id: str, page_index: int, request: Request,
                               subject: Subject = Depends(current_subject)):
        image = request.app.state.artifacts.slide_visual_image(
            subject, artifact_id, page_index, request.app.state.documents)
        if image is None:
            raise HTTPException(status_code=404, detail="SLIDE_IMAGE_NOT_FOUND")
        return Response(image, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})

    @app.post("/api/v1/artifacts/{artifact_id}/reflect")
    def reflect_artifact(artifact_id: str, body: ReflectionRequest, request: Request,
                         subject: Subject = Depends(current_subject)):
        item = request.app.state.artifacts.get(subject, artifact_id, request.app.state.documents)
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        if not request.app.state.reflection_enabled:
            raise HTTPException(status_code=503, detail="REFLECTION_NOT_CONFIGURED")
        try:
            model = request.app.state.reflection_model or OpenAIReflectionModel()
            result = request.app.state.artifacts.reflect(
                subject, artifact_id, request.app.state.documents, model,
                body.draft_token, body.request_id,
                presentation_style=preferred_answer_style(request, subject))
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except ReflectionInvalid as exc:
            code = str(exc)
            status = 503 if code in ("MODEL_UNAVAILABLE", "REFLECTION_BUDGET_EXCEEDED") else 422
            raise HTTPException(status_code=status, detail=code) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="MODEL_UNAVAILABLE") from exc
        if result is None:
            record_event(request, subject, "artifact.reflect", "artifact", artifact_id, "denied")
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.reflect", "artifact", artifact_id, "success")
        return result

    @app.get("/api/v1/artifacts/{artifact_id}/collaboration-run", response_model=CollaborationRunResponse)
    def get_collaboration_run(artifact_id: str, request: Request,
                              subject: Subject = Depends(current_subject)):
        item = request.app.state.artifacts.get(subject, artifact_id, request.app.state.documents)
        if item is None:
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        run = collaboration_runs_repository().get_latest(
            subject, artifact_id, request.app.state.artifacts, request.app.state.documents)
        if run is None:
            raise HTTPException(status_code=404, detail="COLLABORATION_RUN_NOT_FOUND")
        return run

    @app.post("/api/v1/artifacts/{artifact_id}/confirm")
    def confirm_artifact(artifact_id: str, body: ConfirmRequest, request: Request,
                         subject: Subject = Depends(current_subject)):
        if any(not heading.strip() or len(heading) > 100 for heading in body.outline):
            raise HTTPException(status_code=422, detail="INVALID_ARTIFACT")
        try:
            item = request.app.state.artifacts.confirm(subject, artifact_id, request.app.state.documents,
                                                       body.outline, body.draft_token)
        except SourceVersionChanged as exc:
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        except DraftChanged as exc:
            raise HTTPException(status_code=409, detail="DRAFT_CHANGED") from exc
        except ReviewRequired as exc:
            raise HTTPException(status_code=409, detail="REVIEW_REQUIRED") from exc
        if item is None:
            record_event(request, subject, "artifact.confirm", "artifact", artifact_id, "denied")
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.confirm", "artifact", artifact_id, "success")
        return item

    @app.get("/api/v1/artifacts/{artifact_id}/download")
    def download_artifact(artifact_id: str, request: Request, subject: Subject = Depends(current_subject)):
        try:
            result = request.app.state.artifacts.download(subject, artifact_id, request.app.state.documents)
        except SourceVersionChanged as exc:
            record_event(request, subject, "artifact.download", "artifact", artifact_id, "denied")
            raise HTTPException(status_code=409, detail="SOURCE_VERSION_CHANGED") from exc
        if result is None:
            record_event(request, subject, "artifact.download", "artifact", artifact_id, "denied")
            raise HTTPException(status_code=404, detail="ARTIFACT_NOT_FOUND")
        record_event(request, subject, "artifact.download", "artifact", artifact_id, "success")
        kind, content = result
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document" if kind == "docx" else "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        return Response(content, media_type=media_type,
                        headers={"Content-Disposition": f'attachment; filename="{artifact_id}.{kind}"'})

    return propose_artifact_edit
