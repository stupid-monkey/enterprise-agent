"""Minimal authenticated service boundary. No legacy Chroma query is exposed."""

import os
import json
import threading
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.auth import LocalAuth, account_from_environment
from app.api.answer_style import classify_answer_style, format_grounded_paragraphs
from app.api.audit import AuditRepository
from app.api.artifacts import (ArtifactRepository, CompositionConflict, CompositionNoEvidence,
                               DraftChanged, EditSourceTooLarge, InvalidEdit, InvalidNote, InvalidReview,
                               ReviewRequired, SourceVersionChanged)
from app.api.artifact_routes import (ArtifactEditRequest, ArtifactRequest, CollaborationRequest,
                                     CollaborationRunResponse, ComparisonReview, ComposeFromAnswerRequest,
                                     ComposeFromQuestionRequest, CompoundTaskResponse, ConfirmRequest,
                                     NotesRequest, ReflectionRequest, SectionNote, SlideOutlineRequest,
                                     SlideVisualRequest, ReviewRequest, register_artifact_routes)
from app.api.collaboration import CollaborationInvalid, CollaborationModel
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.slide_visuals import UnsplashPhotoProvider
from app.api.conditional_answers import (ConditionEvidence, ConditionResolver, OpenAIConditionResolver,
                                         local_year_entitlement, relevant_condition, validate_decision)
from app.api.conversations import ConversationRepository
from app.api.conversation_routes import register_conversation_routes
from app.api.conversation_answer_routes import register_conversation_answer_routes
from app.api.file_conversation import create_file_conversation_handlers
from app.api.pg_conversations import PgConversationRepository
from app.api.documents import DocumentRepository
from app.api.document_routes import (DocumentDetail, DocumentPreview, DocumentSummary,
                                     document_summary, register_document_routes)
from app.api.search_cache import RedisSearchCache
from app.api.gpt_answers import OpenAIQuoteSelector, QuoteSelector
from app.api.knowledge_schemas import (AgentToolTaskRequest, AnswerResponse, Citation,
                                       QuestionRequest, ReactResponse, WorkflowRunResponse)
from app.api.knowledge_routes import register_knowledge_routes
from app.api.hybrid_runtime import HybridCandidateClient, supported_hybrid_quotes
from app.api.general_chat import GeneralResponder
from app.api.intent_model import IntentClassifier, IntentDecision, focus_supported
from app.api.memory_suggestions import MemorySuggester
from app.api.memory_delete_relay import MemoryDeleteRelayWorker
from app.api.memory_enqueue_relay import MemoryEnqueueRelayWorker
from app.api.memory_worker import MemorySuggestionWorker, memory_failure_code
from app.api.pg_user_memories import PgUserMemoryRepository
from app.api.postgres_memory_service import PostgresMemoryService
from app.api.meeting_rooms import MeetingRoomRepository
from app.api.meeting_minutes import MinutesModel
from app.api.meeting_routes import (MeetingMemberInput, MeetingMessageInput,
                                    MeetingRoomInput, register_meeting_routes)
from app.api.user_memories import UserMemoryRepository
from app.api.memory_routes import (MemoryEpisodeResponse, MemoryInput, MemoryResponse,
                                   MemorySettingsInput, MemorySuggestionFailureResponse,
                                   MemorySuggestionResponse, register_memory_routes)
from app.api.workflow_answers import grounded_extract, run_knowledge_workflow
from app.api.workflow_runs import WorkflowRunRepository
from app.agent.react import ReactModel
from app.agent.tool_registry import (ToolScope, create_answer_document_draft,
                                     propose_selected_file_edit, run_knowledge_tool_loop)
from app.agent.reflection import OpenAIReflectionModel, ReflectionInvalid, ReflectionModel
from app.security.policy import Subject, UserRole
from app.workflow.graph import WorkResult


logger = logging.getLogger(__name__)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class MeResponse(BaseModel):
    user_id: str
    org_id: str
    department_ids: list[str]
    clearance: str
    role: UserRole



class AccountResponse(MeResponse):
    username: str



class AccessChange(BaseModel):
    user_id: str = Field(min_length=1)
    denied: bool



class PresentationBrief(BaseModel):
    model_config = ConfigDict(extra="forbid")
    purpose: str = Field(min_length=2, max_length=160)
    audience: str = Field(min_length=2, max_length=100)
    focus: str = Field(min_length=2, max_length=500)
    page_count: int | None = Field(default=None, ge=1, le=10, strict=True)
    theme: Literal["brief", "strategy"] = "brief"

    @field_validator("purpose", "audience", "focus")
    @classmethod
    def nonblank(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 2:
            raise ValueError("PRESENTATION_FIELD_REQUIRED")
        return stripped


class ConversationQuestion(QuestionRequest):
    conversation_id: str | None = None
    mode: str = "extract"
    workflow_run_id: str | None = None
    artifact_id: str | None = Field(default=None, min_length=1, max_length=80)
    source_document_id: str | None = Field(default=None, min_length=1, max_length=80)
    selected_document_ids: list[str] = Field(default_factory=list, max_length=10)
    task_request_id: str | None = Field(default=None, min_length=8, max_length=80)
    presentation_brief: PresentationBrief | None = None


class ConversationAnswer(BaseModel):
    conversation_id: str
    answer: AnswerResponse


class ConversationSummary(BaseModel):
    id: str
    title: str
    updated_at: str
    turn_count: int


class ConversationTurn(BaseModel):
    question: str
    mode: str
    answer: AnswerResponse


class ConversationDetail(BaseModel):
    id: str
    title: str
    updated_at: str
    turns: list[ConversationTurn]



class AuditEventResponse(BaseModel):
    id: int
    occurred_at: str
    org_id: str
    actor_id: str
    action: str
    resource_type: str
    resource_id: str
    outcome: str
    trace_id: str



def create_app(auth: LocalAuth | None = None, documents: DocumentRepository | None = None,
               artifacts: ArtifactRepository | None = None, quote_selector: QuoteSelector | None = None,
               audit: AuditRepository | None = None,
               conversations: ConversationRepository | PgConversationRepository | None = None,
               general_responder: GeneralResponder | None = None,
               intent_classifier: IntentClassifier | None = None,
               auto_memory: bool | None = None,
               workflow_runs: WorkflowRunRepository | None = None,
               memories: UserMemoryRepository | PostgresMemoryService | None = None,
               memory_suggester: MemorySuggester | None = None,
               collaboration_model: CollaborationModel | None = None,
               collaboration_runs: CollaborationRunRepository | None = None,
               react_model: ReactModel | None = None,
               reflection_model: ReflectionModel | None = None,
               meeting_rooms: MeetingRoomRepository | None = None,
               minutes_model: MinutesModel | None = None,
               slide_photo_provider: UnsplashPhotoProvider | None = None,
               condition_resolver: ConditionResolver | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(current_app: FastAPI):
        memory_worker.reset_stop()
        current_app.state.memories.recover_suggestion_jobs()
        memory_worker.start()
        relay_stop = threading.Event()
        relay_thread = None
        enqueue_thread = None
        if current_app.state.postgres_memory_enabled:
            memory_service = current_app.state.memories
            relay = MemoryDeleteRelayWorker(
                current_app.state.conversations,
                lambda: PgUserMemoryRepository(memory_service.dsn,
                                               schema=memory_service.schema),
                poll_seconds=1.0)
            relay_thread = threading.Thread(target=relay.run_until_stopped,
                                            args=(relay_stop,), daemon=True,
                                            name="memory-delete-relay")
            relay_thread.start()
            enqueue_relay = MemoryEnqueueRelayWorker(
                current_app.state.conversations, memory_service,
                poll_seconds=1.0, on_enqueued=memory_worker.start)
            enqueue_thread = threading.Thread(target=enqueue_relay.run_until_stopped,
                                              args=(relay_stop,), daemon=True,
                                              name="memory-enqueue-relay")
            enqueue_thread.start()
        current_app.state.memory_relay_thread = relay_thread
        current_app.state.memory_enqueue_thread = enqueue_thread
        try:
            yield
        finally:
            relay_stop.set()
            memory_worker.stop()
            if relay_thread is not None:
                relay_thread.join(timeout=5)
            if enqueue_thread is not None:
                enqueue_thread.join(timeout=5)
            memory_worker.join(timeout=5)

    app = FastAPI(title="Enterprise Agent API", version="0.1.0", lifespan=lifespan)
    app.state.auth = auth if auth is not None else LocalAuth(account_from_environment())
    local_demo = os.getenv("APP_ENV", "").lower() == "local" and os.getenv("ENABLE_DEV_ACCOUNTS", "").lower() == "true"
    catalog_name = "demo_documents.sqlite3" if local_demo else "documents.sqlite3"
    catalog_path = Path(__file__).resolve().parents[2] / "data" / catalog_name if auth is None else ":memory:"
    cache_url = os.getenv("REDIS_CACHE_URL", "").strip() if auth is None else ""
    search_cache = RedisSearchCache(cache_url) if cache_url else None
    shadow_outbox = (os.getenv("SHADOW_INDEX_OUTBOX", "").lower() == "true"
                     if auth is None else False)
    app.state.documents = (documents if documents is not None else
                           DocumentRepository(catalog_path, seed_demo=local_demo and auth is None,
                                              search_cache=search_cache,
                                              record_index_events=shadow_outbox,
                                              require_sensitive_model_approval=(
                                                  os.getenv("REQUIRE_SENSITIVE_MODEL_APPROVAL", "true").lower()
                                                  != "false")))
    hybrid_url = os.getenv("HYBRID_SEARCH_URL", "").strip() if auth is None else ""
    app.state.hybrid_client = (HybridCandidateClient(hybrid_url)
                               if os.getenv("ENABLE_HYBRID_FALLBACK", "false").lower() == "true"
                               and hybrid_url and shadow_outbox else None)
    meeting_path = Path(__file__).resolve().parents[2] / "data" / ("demo_meeting_rooms.sqlite3" if local_demo else "meeting_rooms.sqlite3") if auth is None else ":memory:"
    app.state.meeting_rooms = meeting_rooms if meeting_rooms is not None else MeetingRoomRepository(meeting_path)
    artifacts_name = "demo_artifacts.sqlite3" if local_demo else "artifacts.sqlite3"
    artifacts_path = Path(__file__).resolve().parents[2] / "data" / artifacts_name if auth is None else ":memory:"
    app.state.artifacts = artifacts if artifacts is not None else ArtifactRepository(artifacts_path)
    photo_key = os.getenv("UNSPLASH_ACCESS_KEY", "").strip() if auth is None else ""
    app.state.slide_photo_provider = slide_photo_provider or (UnsplashPhotoProvider(photo_key) if photo_key else None)
    audit_path = Path(__file__).resolve().parents[2] / "data" / ("demo_audit.sqlite3" if local_demo else "audit.sqlite3") if auth is None else ":memory:"
    app.state.audit = audit if audit is not None else AuditRepository(audit_path)
    conversation_path = Path(__file__).resolve().parents[2] / "data" / ("demo_conversations.sqlite3" if local_demo else "conversations.sqlite3") if auth is None else ":memory:"
    memory_backend = (os.getenv("MEMORY_BACKEND", "sqlite").strip().lower()
                      if memories is None else
                      ("postgres" if isinstance(memories, PostgresMemoryService) else "sqlite"))
    if memory_backend not in ("sqlite", "postgres"):
        raise ValueError("INVALID_MEMORY_BACKEND")
    conversation_backend = (os.getenv("CONVERSATION_BACKEND", "sqlite").strip().lower()
                            if conversations is None else
                            ("postgres" if isinstance(conversations, PgConversationRepository) else "sqlite"))
    if conversation_backend not in ("sqlite", "postgres"):
        raise ValueError("INVALID_CONVERSATION_BACKEND")
    if conversation_backend == "postgres" and memory_backend != "postgres" and conversations is None:
        raise ValueError("POSTGRES_CONVERSATIONS_REQUIRE_POSTGRES_MEMORY")
    if conversations is not None:
        app.state.conversations = conversations
    elif conversation_backend == "postgres":
        app.state.conversations = PgConversationRepository(
            os.getenv("MEMORY_DATABASE_URL", ""),
            schema=os.getenv("MEMORY_SCHEMA", "memory"))
    else:
        app.state.conversations = ConversationRepository(
            conversation_path, enable_delete_outbox=memory_backend == "postgres")
    app.state.postgres_conversations_enabled = conversation_backend == "postgres"
    memories_path = Path(__file__).resolve().parents[2] / "data" / ("demo_user_memories.sqlite3" if local_demo else "user_memories.sqlite3") if auth is None else ":memory:"
    app.state.auto_memory_enabled = (auto_memory if auto_memory is not None else
                                     auth is None and os.getenv("AUTO_MEMORY", "true").lower() != "false")
    if memories is not None:
        app.state.memories = memories
    elif memory_backend == "postgres":
        service = PostgresMemoryService(
            os.getenv("MEMORY_DATABASE_URL", ""), app.state.conversations,
            schema=os.getenv("MEMORY_SCHEMA", "memory"),
            default_auto_suggest=app.state.auto_memory_enabled)
        try:
            service.verify_import_manifest(
                os.getenv("MEMORY_CUTOVER_MEMORY_SHA256", ""),
                os.getenv("MEMORY_CUTOVER_CONVERSATION_SHA256", ""))
        except Exception:
            service.close()
            raise
        app.state.memories = service
    else:
        app.state.memories = UserMemoryRepository(
            memories_path, default_auto_suggest=app.state.auto_memory_enabled)
    app.state.postgres_memory_enabled = memory_backend == "postgres"
    app.state.memory_relay_thread = None
    app.state.memory_enqueue_thread = None
    app.state.memory_suggester = memory_suggester
    memory_worker = MemorySuggestionWorker(app, memory_failure_code)
    runs_path = Path(__file__).resolve().parents[2] / "data" / ("demo_workflow_runs.sqlite3" if local_demo else "workflow_runs.sqlite3") if auth is None else ":memory:"
    app.state.workflow_runs = workflow_runs
    workflow_runs_lock = threading.Lock()
    collaboration_runs_path = (Path(__file__).resolve().parents[2] / "data" /
                               ("demo_collaboration_runs.sqlite3" if local_demo else "collaboration_runs.sqlite3")
                               if auth is None else ":memory:")
    app.state.collaboration_runs = collaboration_runs
    collaboration_runs_lock = threading.Lock()

    def collaboration_runs_repository() -> CollaborationRunRepository:
        if app.state.collaboration_runs is None:
            with collaboration_runs_lock:
                if app.state.collaboration_runs is None:
                    app.state.collaboration_runs = CollaborationRunRepository(collaboration_runs_path)
        return app.state.collaboration_runs

    def runs_repository() -> WorkflowRunRepository:
        if app.state.workflow_runs is None:
            with workflow_runs_lock:
                if app.state.workflow_runs is None:
                    app.state.workflow_runs = WorkflowRunRepository(runs_path)
        return app.state.workflow_runs
    gpt_configured = os.getenv("ENABLE_GPT_ANSWERS", "").lower() == "true" and bool(os.getenv("OPENAI_API_KEY", "").strip())
    app.state.gpt_enabled = quote_selector is not None or gpt_configured
    app.state.collaboration_model = collaboration_model
    app.state.collaboration_enabled = collaboration_model is not None or bool(os.getenv("OPENAI_API_KEY", "").strip())
    app.state.react_model = react_model
    app.state.react_enabled = react_model is not None or bool(os.getenv("OPENAI_API_KEY", "").strip())
    app.state.agentic_research_enabled = (
        app.state.react_enabled and os.getenv("ENABLE_AGENTIC_RESEARCH", "true").lower() == "true"
    )
    app.state.auto_react_enabled = (
        app.state.react_enabled
        and (auth is None or react_model is not None)
        and os.getenv("AUTO_REACT", "true").lower() != "false"
    )
    app.state.reflection_model = reflection_model
    app.state.reflection_enabled = reflection_model is not None or bool(os.getenv("OPENAI_API_KEY", "").strip())
    # Real deployments auto-run the internal reflection step; injected in-memory test apps opt in explicitly.
    app.state.auto_reflection_enabled = (
        app.state.reflection_enabled
        and (auth is None or reflection_model is not None)
        and os.getenv("AUTO_REFLECTION", "true").lower() != "false"
    )
    app.state.quote_selector = quote_selector
    app.state.general_responder = general_responder
    app.state.general_enabled = general_responder is not None or bool(os.getenv("OPENAI_API_KEY", "").strip())
    app.state.intent_classifier = intent_classifier
    app.state.ai_intent_enabled = (intent_classifier is not None or
        (auth is None and bool(os.getenv("OPENAI_API_KEY", "").strip())
         and os.getenv("ENABLE_AI_INTENT_ROUTER", "true").lower() != "false"))
    app.state.minutes_model = minutes_model

    @app.middleware("http")
    async def add_trace_id(request: Request, call_next):
        trace_id = uuid4().hex
        request.state.trace_id = trace_id
        response = await call_next(request)
        response.headers["X-Trace-Id"] = trace_id
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"status": "error", "code": exc.detail, "trace_id": request.state.trace_id},
            headers={"X-Trace-Id": request.state.trace_id},
        )

    def current_token(request: Request) -> str:
        authorization = request.headers.get("Authorization", "")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(status_code=401, detail="UNAUTHENTICATED")
        return token

    def current_subject(request: Request, token: str = Depends(current_token)) -> Subject:
        subject = request.app.state.auth.resolve(token)
        if subject is None:
            raise HTTPException(status_code=401, detail="UNAUTHENTICATED")
        return subject

    def record_event(request: Request, subject: Subject, action: str, resource_type: str,
                     resource_id: str, outcome: str) -> None:
        request.app.state.audit.record(
            org_id=subject.org_id, actor_id=subject.user_id, action=action,
            resource_type=resource_type, resource_id=resource_id, outcome=outcome,
            trace_id=request.state.trace_id,
        )

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request):
        if not request.app.state.auth.configured:
            raise HTTPException(status_code=503, detail="AUTH_NOT_CONFIGURED")
        if request.app.state.postgres_conversations_enabled:
            try:
                request.app.state.conversations.healthy()
            except Exception as exc:
                raise HTTPException(status_code=503, detail="CONVERSATION_BACKEND_UNAVAILABLE") from exc
        if request.app.state.postgres_memory_enabled:
            try:
                request.app.state.memories.healthy()
            except Exception as exc:
                logger.warning("Memory readiness failure type=%s cause_type=%s",
                               type(exc).__name__,
                               type(exc.__cause__).__name__ if exc.__cause__ else "none")
                raise HTTPException(status_code=503, detail="MEMORY_BACKEND_UNAVAILABLE") from exc
            relay_thread = request.app.state.memory_relay_thread
            if relay_thread is not None and not relay_thread.is_alive():
                raise HTTPException(status_code=503, detail="MEMORY_DELETE_RELAY_UNAVAILABLE")
            enqueue_thread = request.app.state.memory_enqueue_thread
            if enqueue_thread is not None and not enqueue_thread.is_alive():
                raise HTTPException(status_code=503, detail="MEMORY_ENQUEUE_RELAY_UNAVAILABLE")
        return {"status": "ready"}

    @app.get("/api/v1/admin/memory-status")
    def memory_status(request: Request,
                      subject: Subject = Depends(current_subject)):
        if subject.role != UserRole.SYSTEM_ADMIN:
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        if not request.app.state.postgres_memory_enabled:
            return {"backend": "sqlite", "queued_jobs": request.app.state.memories.suggestion_job_count()}
        return {
            "backend": "postgres",
            "queued_jobs": request.app.state.memories.suggestion_job_count(),
            "pending_enqueue_events": request.app.state.conversations.pending_memory_event_count(),
            "delete_outbox": request.app.state.conversations.delete_outbox_metrics(),
            "enqueue_relay_alive": bool(request.app.state.memory_enqueue_thread and
                                        request.app.state.memory_enqueue_thread.is_alive()),
            "delete_relay_alive": bool(request.app.state.memory_relay_thread and
                                       request.app.state.memory_relay_thread.is_alive()),
        }

    @app.post("/api/v1/auth/login", response_model=TokenResponse)
    def login(body: LoginRequest, request: Request):
        token = request.app.state.auth.login(body.username, body.password)
        if token is None:
            raise HTTPException(status_code=401, detail="INVALID_CREDENTIALS")
        subject = request.app.state.auth.resolve(token)
        record_event(request, subject, "auth.login", "session", subject.user_id, "success")
        return TokenResponse(access_token=token)

    @app.post("/api/v1/auth/logout", status_code=204)
    def logout(request: Request, subject: Subject = Depends(current_subject), token: str = Depends(current_token)):
        request.app.state.auth.logout(token)
        record_event(request, subject, "auth.logout", "session", subject.user_id, "success")

    @app.get("/api/v1/me", response_model=MeResponse)
    def me(subject: Subject = Depends(current_subject)):
        return MeResponse(
            user_id=subject.user_id,
            org_id=subject.org_id,
            department_ids=sorted(subject.department_ids),
            clearance=subject.clearance.name,
            role=subject.role,
        )

    register_memory_routes(app, current_subject, record_event)

    @app.get("/api/v1/capabilities")
    def capabilities(subject: Subject = Depends(current_subject)):
        return {"gpt_quotes": app.state.gpt_enabled,
                "collaboration": app.state.collaboration_enabled,
                "online_slide_images": app.state.slide_photo_provider is not None,
                "react": app.state.react_enabled,
                "agentic_research": app.state.agentic_research_enabled,
                "reflection": app.state.reflection_enabled}

    @app.get("/api/v1/admin/accounts", response_model=list[AccountResponse])
    def list_accounts(request: Request, subject: Subject = Depends(current_subject)):
        if subject.role != UserRole.SYSTEM_ADMIN:
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        return [
            AccountResponse(
                username=username,
                user_id=account.user_id,
                org_id=account.org_id,
                department_ids=sorted(account.department_ids),
                clearance=account.clearance.name,
                role=account.role,
            )
            for username, account in request.app.state.auth.list_accounts()
            if account.org_id == subject.org_id
        ]

    @app.get("/api/v1/admin/audit-events", response_model=list[AuditEventResponse])
    def list_audit_events(request: Request, subject: Subject = Depends(current_subject)):
        if subject.role != UserRole.SYSTEM_ADMIN:
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        return request.app.state.audit.list_for_org(subject.org_id)

    register_meeting_routes(app, current_subject, record_event)

    register_document_routes(app, current_subject, record_event)

    def preferred_answer_style(request: Request, subject: Subject):
        preference = next((item["value"] for item in request.app.state.memories.list_for(subject)
                           if item["kind"] == "answer_preference"), None)
        return classify_answer_style(preference)

    def style_knowledge_answer(answer: AnswerResponse, request: Request,
                               subject: Subject) -> AnswerResponse:
        if answer.status != "evidence_ready":
            return answer
        paragraphs = format_grounded_paragraphs(
            answer.paragraphs, answer.citations, preferred_answer_style(request, subject))
        return answer.model_copy(update={"paragraphs": paragraphs})

    def hybrid_fallback_answer(question: str, request: Request, subject: Subject,
                               *, area: str | None = None) -> AnswerResponse | None:
        client = request.app.state.hybrid_client
        if client is None or not (app.state.quote_selector or os.getenv("OPENAI_API_KEY", "").strip()):
            return None
        # A single request can pass through direct extraction and ReAct; do not repeat the remote call.
        if getattr(request.state, "hybrid_attempted", False):
            return None
        request.state.hybrid_attempted = True
        try:
            selector = request.app.state.quote_selector
            if selector is None:
                from app.llm.client import MODEL_NAME, create_llm_client
                selector = OpenAIQuoteSelector(create_llm_client(timeout=12, max_retries=0), MODEL_NAME)
            pairs = supported_hybrid_quotes(request.app.state.documents, subject, question,
                                            area, client, selector)
        except Exception as exc:
            logger.warning("Hybrid fallback setup failed error_type=%s", type(exc).__name__)
            return None
        if not pairs:
            return None
        answer = AnswerResponse(
            status="evidence_ready", paragraphs=[quote for _, quote in pairs],
            citations=[Citation(document_id=hit.document.document_id, title=hit.document.title,
                                version=hit.document.version, location=hit.location,
                                excerpt=hit.text[:240]) for hit, _ in pairs])
        return answer

    def answer_from_work_result(question: str, result: WorkResult, request: Request,
                                subject: Subject) -> AnswerResponse:
        if result.status == "failed":
            raise HTTPException(status_code=503, detail=result.error_code or "WORKFLOW_FAILED")
        if result.status == "no_evidence":
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        paragraphs = []
        citations = []
        for evidence in result.evidence:
            record = request.app.state.documents.get_visible(subject, evidence.document_id)
            if record is None or record.version != evidence.version_id:
                continue
            excerpt = grounded_extract(question, evidence, record.title)
            if excerpt is None:
                continue
            paragraphs.append(excerpt)
            citations.append(Citation(document_id=record.document_id, title=record.title,
                                      version=record.version, location=evidence.location,
                                      excerpt=evidence.text[:240]))
            if len(citations) == 3:
                break
        if not citations:
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        return AnswerResponse(status="evidence_ready", paragraphs=paragraphs, citations=citations)

    def answer_from_react_result(result: dict, request: Request, subject: Subject) -> AnswerResponse:
        if result["status"] == "failed":
            raise HTTPException(status_code=503, detail=result.get("error_code") or "REACT_FAILED")
        citations = []
        for citation in result.get("citations", []):
            record = request.app.state.documents.get_visible(subject, citation["document_id"])
            if record is None or record.version != citation["version"]:
                raise HTTPException(status_code=409, detail="SOURCE_UNAVAILABLE")
            citations.append(Citation(document_id=record.document_id, title=record.title,
                                      version=record.version, location=citation["location"]))
        return AnswerResponse(status=result["status"], paragraphs=result["paragraphs"], citations=citations)

    def require_focus(answer: AnswerResponse, decision: IntentDecision) -> AnswerResponse:
        focus_terms = decision.focus_terms
        if not focus_terms or not answer.citations:
            return answer
        if len(answer.paragraphs) != len(answer.citations):
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        retained = [(paragraph, citation) for paragraph, citation in zip(answer.paragraphs, answer.citations)
                    if focus_supported(focus_terms, citation.title, citation.excerpt + paragraph,
                                       decision.search_query)]
        if not retained:
            return AnswerResponse(status="no_evidence", paragraphs=["未找到足够的授权资料依据，无法回答。"], citations=[])
        return AnswerResponse(status=answer.status, paragraphs=[item[0] for item in retained],
                              citations=[item[1] for item in retained])

    def include_document_intent(answer: AnswerResponse, decision: IntentDecision) -> AnswerResponse:
        if decision.document_requested and answer.status == "evidence_ready" and answer.citations:
            answer.document_requested = True
        return answer

    def resolve_answer_conditions(question: str, answer: AnswerResponse,
                                  request: Request, subject: Subject) -> AnswerResponse:
        if answer.status != "evidence_ready" or not answer.citations:
            return answer
        evidence = [ConditionEvidence(citation.title, (citation.excerpt or "") + "\n" +
                                      (answer.paragraphs[index] if index < len(answer.paragraphs) else ""))
                    for index, citation in enumerate(answer.citations)]
        if not relevant_condition(question, evidence):
            return answer
        decision = local_year_entitlement(question, evidence)
        if decision is None:
            if not all(request.app.state.documents.model_use_allowed(
                    subject, citation.document_id, citation.version)
                    for citation in answer.citations):
                return answer
            try:
                decision = (condition_resolver or OpenAIConditionResolver()).resolve(question, evidence)
            except Exception as exc:
                logger.warning("Condition resolution fallback error_type=%s", type(exc).__name__)
                return answer
        validated = validate_decision(decision, evidence, question)
        if validated is None:
            return answer
        if validated.kind == "answer":
            return AnswerResponse(status="answered", paragraphs=[validated.text],
                                  citations=[answer.citations[validated.evidence_index]])
        return AnswerResponse(status="needs_clarification", paragraphs=[validated.prompt],
                              citations=[answer.citations[validated.evidence_index]], clarification={
                                  "field": validated.field, "prompt": validated.prompt,
                                  "input_type": validated.input_type, "unit": validated.unit,
                                  "options": list(validated.options), "original_question": question})

    def react_or_grounded_extract(question: QuestionRequest, request: Request,
                                  subject: Subject) -> AnswerResponse:
        """Answer exact authorized excerpts first; use ReAct for lexical misses."""
        direct = None
        try:
            grounded = run_knowledge_workflow(subject, request.app.state.documents,
                                               question.question, area=question.area)
            direct = answer_from_work_result(question.question, grounded, request, subject)
            if direct.status == "evidence_ready":
                return direct
            hybrid = hybrid_fallback_answer(question.question, request, subject, area=question.area)
            if hybrid is not None:
                return hybrid
        except Exception as exc:
            logger.warning("Direct extract raised %s; trying ReAct", type(exc).__name__)
        try:
            result = run_knowledge_tool_loop(
                question.question, subject, request.app.state.documents,
                request.app.state.react_model, area=question.area)
            logger.info("ReAct trace_id=%s status=%s trace=%s", request.state.trace_id,
                        result["status"], json.dumps(result["trace"], ensure_ascii=False))
            if result["status"] != "failed":
                return answer_from_react_result(result, request, subject)
            logger.warning("ReAct failed; keeping authorized extract, reason=%s", result.get("error_code"))
        except Exception as exc:
            logger.warning("ReAct raised %s; keeping authorized extract", type(exc).__name__)
        if direct is not None:
            return direct
        raise HTTPException(status_code=503, detail="KNOWLEDGE_UNAVAILABLE")

    gpt_answer = register_knowledge_routes(
        app, current_subject, record_event, runs_repository,
        collaboration_runs_repository, style_knowledge_answer,
        hybrid_fallback_answer, answer_from_work_result, preferred_answer_style,
    )

    register_conversation_routes(app, current_subject, record_event, runs_repository,
                                 ConversationSummary, ConversationDetail)

    propose_artifact_edit = register_artifact_routes(
        app, current_subject, record_event, collaboration_runs_repository,
        preferred_answer_style,
    )

    answer_document_permission, stream_selected_file = create_file_conversation_handlers(
        ConversationQuestion, ConversationAnswer, preferred_answer_style,
        propose_artifact_edit, collaboration_runs_repository,
    )

    register_conversation_answer_routes(
        app, current_subject, ConversationQuestion, ConversationAnswer,
        runs_repository, gpt_answer, react_or_grounded_extract,
        answer_from_work_result, hybrid_fallback_answer, require_focus,
        resolve_answer_conditions, style_knowledge_answer,
        include_document_intent, memory_worker.schedule,
        answer_document_permission, stream_selected_file,
    )

    @app.put("/api/v1/admin/documents/{document_id}/deny", status_code=204)
    def set_document_deny(document_id: str, body: AccessChange, request: Request, subject: Subject = Depends(current_subject)):
        if subject.role != UserRole.SYSTEM_ADMIN:
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        valid_user = any(
            account.user_id == body.user_id and account.org_id == subject.org_id
            for _, account in request.app.state.auth.list_accounts()
        )
        if not valid_user:
            raise HTTPException(status_code=404, detail="USER_NOT_FOUND")
        if not request.app.state.documents.set_denied(subject.org_id, document_id, body.user_id, body.denied):
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record_event(request, subject, "document.deny" if body.denied else "document.allow",
                     "document", document_id, "success")

    return app


app = create_app()
