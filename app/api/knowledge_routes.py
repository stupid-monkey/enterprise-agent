"""Authenticated knowledge-answer, tool-task, and checkpoint endpoints."""

import json
import logging
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Request

from app.agent.react import OpenAIReactModel, run_react
from app.agent.tool_registry import ToolScope, run_tool_task
from app.api.collaboration import OpenAICollaborationModel
from app.api.content import relevant_sentences, search_terms
from app.api.gpt_answers import OpenAIQuoteSelector, validate_selection
from app.api.answer_style import format_grounded_paragraphs
from app.api.knowledge_schemas import (AgentToolTaskRequest, AnswerResponse, Citation,
                                       QuestionRequest, ReactResponse, WorkflowRunResponse)
from app.api.workflow_answers import run_knowledge_workflow
from app.security.policy import Subject


logger = logging.getLogger(__name__)


def register_knowledge_routes(
    app: FastAPI,
    current_subject: Callable,
    record_event: Callable,
    runs_repository: Callable,
    collaboration_runs_repository: Callable,
    style_knowledge_answer: Callable,
    hybrid_fallback_answer: Callable,
    answer_from_work_result: Callable,
    preferred_answer_style: Callable,
) -> Callable[[QuestionRequest, Request, Subject], AnswerResponse]:
    """Register knowledge endpoints against the existing answer policy helpers."""
    @app.post("/api/v1/answers", response_model=AnswerResponse)
    def answer(body: QuestionRequest, request: Request, subject: Subject = Depends(current_subject)):
        hits = request.app.state.documents.search_visible(subject, body.question, area=body.area, limit=6)
        if not hits:
            hybrid = hybrid_fallback_answer(body.question, request, subject, area=body.area)
            if hybrid is not None:
                return style_knowledge_answer(hybrid, request, subject)
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        paragraphs = []
        citations = []
        for hit in hits[:3]:
            sentences = relevant_sentences(body.question, hit.text, limit=2)
            if not sentences and len(search_terms(body.question, question=True) & search_terms(hit.document.title)) >= 2:
                sentences = [hit.text[:400]]
            if not sentences:
                continue
            paragraphs.append(" ".join(sentences))
            citations.append(Citation(document_id=hit.document.document_id, title=hit.document.title,
                                      version=hit.document.version, location=hit.location,
                                      excerpt=hit.text[:240]))
        if not citations:
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        return style_knowledge_answer(
            AnswerResponse(status="evidence_ready", paragraphs=paragraphs, citations=citations),
            request, subject)

    @app.post("/api/v1/answers/workflow", response_model=AnswerResponse)
    def workflow_answer(body: QuestionRequest, request: Request, subject: Subject = Depends(current_subject)):
        result = run_knowledge_workflow(subject, request.app.state.documents, body.question, area=body.area)
        answer = answer_from_work_result(body.question, result, request, subject)
        if answer.status == "no_evidence":
            answer = hybrid_fallback_answer(body.question, request, subject, area=body.area) or answer
        return style_knowledge_answer(answer, request, subject)

    @app.post("/api/v1/agent/tool-tasks")
    def agent_tool_task(body: AgentToolTaskRequest, request: Request,
                        subject: Subject = Depends(current_subject)):
        if not request.app.state.collaboration_enabled:
            raise HTTPException(status_code=503, detail="COLLABORATION_NOT_CONFIGURED")
        if (body.tool is None) != (body.arguments is None):
            raise HTTPException(status_code=422, detail="INVALID_TOOL_CHOICE")
        try:
            scope = ToolScope(tuple(body.selected_document_ids), body.source_document_id,
                              body.artifact_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="INVALID_TOOL_SCOPE") from exc
        model = request.app.state.collaboration_model or OpenAICollaborationModel()
        result = run_tool_task(
            body.question, scope, subject, request.app.state.documents,
            request.app.state.artifacts, collaboration_runs_repository(), model,
            body.request_id, photo_provider=request.app.state.slide_photo_provider,
            selection=({"tool": body.tool, "arguments": body.arguments}
                       if body.tool is not None else None))
        record_event(request, subject, "agent.tool_task", "run", request.state.trace_id,
                     result["status"])
        return result

    @app.post("/api/v1/agent/react", response_model=ReactResponse)
    def react_answer(body: QuestionRequest, request: Request,
                     subject: Subject = Depends(current_subject)):
        if not request.app.state.react_enabled:
            raise HTTPException(status_code=503, detail="REACT_NOT_CONFIGURED")
        try:
            model = request.app.state.react_model or OpenAIReactModel()
        except Exception as exc:
            raise HTTPException(status_code=503, detail="REACT_NOT_CONFIGURED") from exc
        result = run_react(body.question, subject, request.app.state.documents,
                           model, area=body.area)
        logger.info("ReAct trace_id=%s status=%s trace=%s", request.state.trace_id,
                    result["status"], json.dumps(result["trace"], ensure_ascii=False))
        if result["status"] == "evidence_ready":
            result["paragraphs"] = format_grounded_paragraphs(
                result["paragraphs"], result["citations"],
                preferred_answer_style(request, subject))
        record_event(request, subject, "agent.react", "run", request.state.trace_id,
                     result["status"])
        return result

    @app.post("/api/v1/knowledge-runs", response_model=WorkflowRunResponse, status_code=201)
    def create_knowledge_run(body: QuestionRequest, request: Request,
                             subject: Subject = Depends(current_subject)):
        try:
            run = runs_repository().create(subject, request.app.state.documents, body.question, body.area)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="WORKFLOW_CHECKPOINT_FAILED") from exc
        return run

    @app.get("/api/v1/knowledge-runs/{run_id}", response_model=WorkflowRunResponse)
    def get_knowledge_run(run_id: str, request: Request, subject: Subject = Depends(current_subject)):
        run = runs_repository().get(subject, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="WORKFLOW_NOT_FOUND")
        return run

    @app.post("/api/v1/knowledge-runs/{run_id}/resume", response_model=AnswerResponse)
    def resume_knowledge_run(run_id: str, request: Request, subject: Subject = Depends(current_subject)):
        run = runs_repository().get(subject, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="WORKFLOW_NOT_FOUND")
        try:
            result = runs_repository().resume(subject, request.app.state.documents, run_id)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="WORKFLOW_CHECKPOINT_FAILED") from exc
        question = runs_repository().question(subject, run_id)
        return style_knowledge_answer(answer_from_work_result(question, result, request, subject),
                                      request, subject)

    @app.post("/api/v1/answers/gpt", response_model=AnswerResponse)
    def gpt_answer(body: QuestionRequest, request: Request, subject: Subject = Depends(current_subject)):
        if not request.app.state.gpt_enabled:
            raise HTTPException(status_code=503, detail="GPT_NOT_CONFIGURED")
        result = run_knowledge_workflow(subject, request.app.state.documents, body.question, area=body.area)
        if result.status == "failed":
            raise HTTPException(status_code=503, detail=result.error_code or "WORKFLOW_FAILED")
        if result.status == "no_evidence":
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        evidence = []
        for item in result.evidence:
            record = request.app.state.documents.get_visible(subject, item.document_id)
            if (record is not None and record.version == item.version_id
                    and request.app.state.documents.model_use_allowed(
                        subject, item.document_id, item.version_id)):
                evidence.append(item)
        if not evidence:
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        try:
            selector = request.app.state.quote_selector
            if selector is None:
                from app.llm.client import MODEL_NAME, create_llm_client
                selector = OpenAIQuoteSelector(create_llm_client(), MODEL_NAME)
            if not all(request.app.state.documents.model_use_allowed(
                    subject, item.document_id, item.version_id) for item in evidence):
                return AnswerResponse(status="no_evidence", paragraphs=[
                    "未找到足够的授权资料依据，无法回答。"], citations=[])
            selected = validate_selection(selector.select(body.question, evidence), evidence)
        except ValueError as exc:
            code = "MODEL_NO_STRUCTURED_OUTPUT" if str(exc) == "MODEL_NO_STRUCTURED_OUTPUT" else "MODEL_UNSUPPORTED_QUOTE"
            raise HTTPException(status_code=502, detail=code) from exc
        except Exception as exc:
            code = "MODEL_AUTH_FAILED" if exc.__class__.__name__ == "AuthenticationError" else "MODEL_UNAVAILABLE"
            raise HTTPException(status_code=503, detail=code) from exc
        paragraphs = []
        citations = []
        for item, quote in selected:
            record = request.app.state.documents.get_visible(subject, item.document_id)
            if (record is None or record.version != item.version_id
                    or not request.app.state.documents.model_use_allowed(
                        subject, item.document_id, item.version_id)):
                continue
            paragraphs.append(quote)
            citations.append(Citation(document_id=record.document_id, title=record.title,
                                      version=record.version, location=item.location,
                                      excerpt=item.text[:240]))
        if not citations:
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        return style_knowledge_answer(
            AnswerResponse(status="evidence_ready", paragraphs=paragraphs, citations=citations),
            request, subject)

    # Conversation endpoints reuse exactly the same handler as /answers/gpt.
    return gpt_answer
