"""Conversation intent, general chat, and answer orchestration routes."""

import json
import logging
import os
import re
import time
from typing import Iterator

from fastapi import Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.context_compression import compress_general_turns
from app.api.general_chat import OpenAIGeneralResponder, local_reply
from app.api.intent import (high_confidence_intent, knowledge_query,
                            needs_deliverable_classification, route_intent)
from app.api.intent_model import IntentDecision, OpenAIIntentClassifier, retrieval_query
from app.api.file_access_questions import parse_file_access_query
from app.api.memory_lifecycle import retrieve_for_question
from app.api.self_identity import (account_question_kind, asks_own_account,
                                   own_account_answer)
from app.api.knowledge_schemas import AnswerResponse, QuestionRequest
from app.security.policy import Subject


logger = logging.getLogger(__name__)


def register_conversation_answer_routes(
    app, current_subject, conversation_question, conversation_answer_model,
    runs_repository, gpt_answer, react_or_grounded_extract,
    answer_from_work_result, hybrid_fallback_answer, require_focus,
    resolve_answer_conditions, style_knowledge_answer,
    include_document_intent, schedule_memory_suggestion,
    answer_document_permission, stream_selected_file,
):
    """Install answer routes with explicit service dependencies from the app factory."""
    ConversationQuestion = conversation_question
    ConversationAnswer = conversation_answer_model
    def conversation_intent(question: str, area: str | None, previous: str | None,
                            request: Request, subject: Subject) -> IntentDecision:
        if asks_own_account(question):
            return IntentDecision("general")
        direct = high_confidence_intent(question, area=area, previous_knowledge=previous)
        if direct is not None and (direct == "general" or not request.app.state.ai_intent_enabled
                                   or not needs_deliverable_classification(question)):
            return IntentDecision(direct)
        if not request.app.state.ai_intent_enabled:
            titles = tuple(item.title for item in request.app.state.documents.list_visible(subject))
            return IntentDecision(route_intent(question, area=area, previous_knowledge=previous,
                                               visible_titles=titles))
        started = time.monotonic()
        try:
            classifier = request.app.state.intent_classifier or OpenAIIntentClassifier(
                timeout=15.0 if needs_deliverable_classification(question) else 8.0)
            classified = classifier.classify(question, previous is not None)
            if not isinstance(classified, IntentDecision) or classified.intent not in ("knowledge", "general"):
                raise ValueError("INTENT_OUTPUT_INVALID")
            logger.info("Intent model result=%s latency_ms=%d", classified.intent,
                        round((time.monotonic() - started) * 1000))
            return classified
        except Exception as exc:
            logger.warning("Intent model fallback error_type=%s latency_ms=%d",
                           type(exc).__name__, round((time.monotonic() - started) * 1000))
            titles = tuple(item.title for item in request.app.state.documents.list_visible(subject))
            return IntentDecision(route_intent(question, area=area, previous_knowledge=previous,
                                               visible_titles=titles))

    @app.post("/api/v1/conversations/answers", response_model=ConversationAnswer)
    def conversation_answer(body: ConversationQuestion, request: Request,
                            subject: Subject = Depends(current_subject)):
        if body.selected_document_ids or body.artifact_id or body.source_document_id:
            if not (body.source_document_id and not body.selected_document_ids
                    and not body.artifact_id and parse_file_access_query(body.question)):
                raise HTTPException(status_code=422, detail="FILE_TARGET_REQUIRES_STREAM")
        if (body.workflow_run_id is None and body.artifact_id is None
                and not body.selected_document_ids and parse_file_access_query(body.question)):
            return answer_document_permission(body, request, subject, stream=False)
        if body.mode not in ("extract", "gpt"):
            raise HTTPException(status_code=422, detail="INVALID_ANSWER_MODE")
        if body.workflow_run_id is not None and body.mode != "extract":
            raise HTTPException(status_code=422, detail="INVALID_WORKFLOW_RUN")
        if body.conversation_id is not None and not request.app.state.conversations.owns(subject, body.conversation_id):
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        detail = (request.app.state.conversations.get(subject, body.conversation_id, request.app.state.documents)
                  if body.conversation_id else None)
        last_turn = detail["turns"][-1] if detail and detail["turns"] else None
        previous = last_turn["question"] if last_turn and last_turn["mode"] in ("extract", "gpt") else None
        if body.workflow_run_id and not runs_repository().matches(
                subject, body.workflow_run_id, body.question, body.area, body.conversation_id):
            raise HTTPException(status_code=404, detail="WORKFLOW_NOT_FOUND")
        decision = (IntentDecision("knowledge") if body.workflow_run_id else
                    conversation_intent(body.question, body.area, previous, request, subject))
        intent = decision.intent
        if intent == "general":
            answer = general_answer(body.question, detail, request, subject)
            mode = "general"
        else:
            run_id = None
            question = QuestionRequest(question=knowledge_query(retrieval_query(decision, body.question), previous), area=body.area)
            if body.mode == "gpt":
                answer = gpt_answer(question, request, subject)
            elif (request.app.state.auto_react_enabled and body.workflow_run_id is None
                  and decision.search_query is None):
                answer = react_or_grounded_extract(question, request, subject)
            else:
                if body.workflow_run_id:
                    run_id = body.workflow_run_id
                    question = QuestionRequest(question=runs_repository().question(subject, run_id), area=body.area)
                else:
                    run_id = runs_repository().create(subject, request.app.state.documents,
                                                      question.question, question.area, body.conversation_id,
                                                      body.question)["id"]
                result = runs_repository().resume(subject, request.app.state.documents, run_id)
                answer = answer_from_work_result(question.question, result, request, subject)
                if answer.status == "no_evidence":
                    answer = hybrid_fallback_answer(question.question, request, subject,
                                                    area=question.area) or answer
            answer = require_focus(answer, decision)
            if body.mode != "gpt":
                answer = resolve_answer_conditions(body.question, answer, request, subject)
                answer = style_knowledge_answer(answer, request, subject)
            answer = include_document_intent(answer, decision)
            mode = body.mode
        conversation_id = request.app.state.conversations.append(
            subject, body.conversation_id, body.question, mode, answer.model_dump(),
            run_id if intent == "knowledge" and body.mode == "extract" else None,
            memory_include_ordinary=(app.state.auto_memory_enabled
                                     if app.state.postgres_memory_enabled and intent == "general"
                                     and not asks_own_account(body.question)
                                     else None))
        if conversation_id is None:
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        if intent == "general" and not asks_own_account(body.question) and not app.state.postgres_memory_enabled:
            schedule_memory_suggestion(subject, body.question, conversation_id, detail)
        return ConversationAnswer(conversation_id=conversation_id, answer=answer)

    def general_chunks(question: str, detail: dict | None, request: Request,
                       subject: Subject) -> Iterator[str]:
        account_kind = account_question_kind(question)
        if account_kind is not None:
            memories = request.app.state.memories.list_for(subject) if account_kind == "identity" else []
            visible_titles = ([item.title for item in request.app.state.documents.list_visible(subject)]
                              if account_kind == "access" else None)
            yield own_account_answer(subject, question, memories, visible_titles)
            return
        fixed = local_reply(question)
        if fixed is not None:
            yield fixed
            return
        if not request.app.state.general_enabled:
            raise HTTPException(status_code=503, detail="GENERAL_CHAT_NOT_CONFIGURED")
        responder = request.app.state.general_responder
        if responder is None:
            from app.llm.client import create_llm_client
            responder = OpenAIGeneralResponder(
                create_llm_client(), os.getenv("GENERAL_OPENAI_MODEL", "gpt-4.1-mini"),
                os.getenv("GENERAL_API_STYLE", "responses"),
            )
        turns = (request.app.state.conversations.general_context(subject, detail["id"])
                 if detail else [])
        turns = [turn for turn in turns if turn["answer"].get("status") == "general"]
        history = [(turn["question"][:1000], "\n".join(turn["answer"]["paragraphs"])[:1200])
                   for turn in turns[-6:]]
        profile = retrieve_for_question(
            request.app.state.memories.list_for(subject),
            request.app.state.memories.list_episodes_for(subject), question)
        conflicts = profile.get("_memory_conflicts")
        if conflicts and not re.search(r"(?:我(?:已经|现在|正式)?决定|我(?:现在)?确定|改为|改用)", question) \
                and re.search(r"(?:什么|哪个|哪种|哪一|是否|目前|当前|最新)", question) \
                and ("?" in question or "？" in question or "什么" in question
                     or "哪" in question or "是否" in question):
            yield f"我记到{conflicts}有不同的决定，暂时无法确定目前采用哪一个。请确认当前方案。"
            return
        if len(turns) > 6:
            profile["_conversation_summary"] = compress_general_turns(turns[:-6], question)
        yield from responder.stream(question, history, profile)

    def general_answer(question: str, detail: dict | None, request: Request,
                       subject: Subject) -> AnswerResponse:
        if not asks_own_account(question) and local_reply(question) is None and not request.app.state.general_enabled:
            raise HTTPException(status_code=503, detail="GENERAL_CHAT_NOT_CONFIGURED")
        try:
            text = "".join(general_chunks(question, detail, request, subject)).strip()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail="MODEL_UNAVAILABLE") from exc
        if not text:
            raise HTTPException(status_code=503, detail="MODEL_UNAVAILABLE")
        return AnswerResponse(status="general", paragraphs=[text], citations=[])

    @app.post("/api/v1/conversations/answers/stream")
    def stream_conversation_answer(body: ConversationQuestion, request: Request,
                                   subject: Subject = Depends(current_subject)):
        return _stream_conversation_answer(body, request, subject)

    def _stream_conversation_answer(body: ConversationQuestion, request: Request,
                                    subject: Subject, *, force_general: bool = False):
        if body.presentation_brief is not None and (body.artifact_id or body.workflow_run_id or
                not (body.source_document_id or body.selected_document_ids)):
            raise HTTPException(status_code=422, detail="PRESENTATION_REQUIRES_FILES")
        if (body.workflow_run_id is None and body.artifact_id is None
                and not body.selected_document_ids and parse_file_access_query(body.question)):
            return answer_document_permission(body, request, subject, stream=True)
        if body.artifact_id or body.source_document_id or body.selected_document_ids:
            if (int(bool(body.artifact_id)) + int(bool(body.source_document_id))
                    + int(bool(body.selected_document_ids)) != 1 or body.workflow_run_id
                    or len(body.selected_document_ids) != len(set(body.selected_document_ids))):
                raise HTTPException(status_code=422, detail="INVALID_FILE_TARGET")
            def ordinary_answer():
                ordinary = body.model_copy(update={"artifact_id": None,
                    "source_document_id": None, "selected_document_ids": []})
                return _stream_conversation_answer(ordinary, request, subject, force_general=True)

            return stream_selected_file(body, request, subject, ordinary_answer)
        if body.mode not in ("extract", "gpt"):
            raise HTTPException(status_code=422, detail="INVALID_ANSWER_MODE")
        if body.workflow_run_id is not None and body.mode != "extract":
            raise HTTPException(status_code=422, detail="INVALID_WORKFLOW_RUN")
        detail = (request.app.state.conversations.get(subject, body.conversation_id, request.app.state.documents)
                  if body.conversation_id else None)
        if body.conversation_id and detail is None:
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        last_turn = detail["turns"][-1] if detail and detail["turns"] else None
        previous = last_turn["question"] if last_turn and last_turn["mode"] in ("extract", "gpt") else None
        if body.workflow_run_id and not runs_repository().matches(
                subject, body.workflow_run_id, body.question, body.area, body.conversation_id):
            raise HTTPException(status_code=404, detail="WORKFLOW_NOT_FOUND")
        decision = (IntentDecision("general") if force_general else
                    IntentDecision("knowledge") if body.workflow_run_id else
                    conversation_intent(body.question, body.area, previous, request, subject))
        intent = decision.intent
        if (intent == "general" and not asks_own_account(body.question)
                and local_reply(body.question) is None and not request.app.state.general_enabled):
            raise HTTPException(status_code=503, detail="GENERAL_CHAT_NOT_CONFIGURED")
        answer = None
        run_id = None
        mode = "general" if intent == "general" else body.mode
        use_react = (intent == "knowledge" and body.mode == "extract"
                     and request.app.state.auto_react_enabled and body.workflow_run_id is None
                     and decision.search_query is None)
        if intent == "knowledge":
            question = QuestionRequest(question=knowledge_query(retrieval_query(decision, body.question), previous), area=body.area)
            if body.mode == "gpt":
                answer = gpt_answer(question, request, subject)
            else:
                if body.workflow_run_id:
                    run_id = body.workflow_run_id
                    question = QuestionRequest(question=runs_repository().question(subject, run_id), area=body.area)
                elif not use_react:
                    run_id = runs_repository().create(subject, request.app.state.documents,
                                                      question.question, question.area, body.conversation_id,
                                                      body.question)["id"]

        def event(kind: str, payload: dict) -> str:
            return f"data: {json.dumps({'type': kind, **payload}, ensure_ascii=False)}\n\n"

        def generate():
            yield event("meta", {"intent": intent, "workflow_run_id": run_id})
            try:
                nonlocal answer
                if use_react:
                    answer = react_or_grounded_extract(question, request, subject)
                elif run_id:
                    result = runs_repository().resume(subject, request.app.state.documents, run_id)
                    answer = answer_from_work_result(question.question, result, request, subject)
                    if answer.status == "no_evidence":
                        answer = hybrid_fallback_answer(question.question, request, subject,
                                                        area=question.area) or answer
                if answer is not None:
                    answer = require_focus(answer, decision)
                    if body.mode != "gpt":
                        answer = resolve_answer_conditions(body.question, answer, request, subject)
                        answer = style_knowledge_answer(answer, request, subject)
                    answer = include_document_intent(answer, decision)

                def sources_still_visible() -> bool:
                    return answer is None or all(
                        (record := request.app.state.documents.get_visible(subject, citation.document_id)) is not None
                        and record.version == citation.version for citation in answer.citations
                    )

                if answer is None:
                    chunks = general_chunks(body.question, detail, request, subject)
                else:
                    text = "\n\n".join(answer.paragraphs)
                    chunks = (text[index:index + 24] for index in range(0, len(text), 24))
                parts = []
                for chunk in chunks:
                    if not sources_still_visible():
                        raise RuntimeError("SOURCE_UNAVAILABLE")
                    parts.append(chunk)
                    yield event("delta", {"text": chunk})
                    if answer is not None:
                        time.sleep(0.025)
                final = answer or AnswerResponse(status="general", paragraphs=["".join(parts)], citations=[])
                if not sources_still_visible():
                    raise RuntimeError("SOURCE_UNAVAILABLE")
                if not "".join(parts).strip():
                    raise RuntimeError("EMPTY_ANSWER")
                conversation_id = request.app.state.conversations.append(
                    subject, body.conversation_id, body.question, mode, final.model_dump(), run_id,
                    memory_include_ordinary=(app.state.auto_memory_enabled
                                             if app.state.postgres_memory_enabled and intent == "general"
                                             and not asks_own_account(body.question)
                                             else None))
                if conversation_id is None:
                    raise RuntimeError("CONVERSATION_NOT_FOUND")
                if intent == "general" and not asks_own_account(body.question) and not app.state.postgres_memory_enabled:
                    schedule_memory_suggestion(subject, body.question, conversation_id, detail)
                yield event("done", {"conversation_id": conversation_id, "answer": final.model_dump(), "intent": intent})
            except Exception as exc:
                code = "MODEL_AUTH_FAILED" if exc.__class__.__name__ == "AuthenticationError" else "ANSWER_STREAM_FAILED"
                logger.warning("Answer stream failed trace_id=%s error_type=%s code=%s",
                               request.state.trace_id, type(exc).__name__, code)
                yield event("error", {"code": code})

        return StreamingResponse(generate(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })
