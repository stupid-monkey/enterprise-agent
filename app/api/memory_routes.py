"""Authenticated owner-facing memory HTTP contract and routes."""

import re
from typing import Callable, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.api.memory_scope import SCOPED_KINDS
from app.api.memory_lifecycle import encode_memory, consolidate, reflection_candidates
from app.api.user_memories import MEMORY_KINDS
from app.security.policy import Subject


class MemoryInput(BaseModel):
    value: str = Field(min_length=1, max_length=160)


class MemoryResponse(BaseModel):
    kind: Literal["role", "task", "answer_preference", "project_decision", "work_rule"]
    value: str
    created_at: str
    updated_at: str
    origin: str = "manual"
    source_conversation_id: str | None = None
    source_conversation_ids: list[str] = Field(default_factory=list)
    expires_at: str | None = None
    id: str | None = None
    scope_key: str | None = None
    evidence_status: str | None = None


class MemorySettingsInput(BaseModel):
    auto_suggest: bool


class MemoryEpisodeResponse(BaseModel):
    id: str
    scope_key: str
    value: str
    source_conversation_id: str
    created_at: str
    updated_at: str
    expires_at: str


class MemorySuggestionResponse(BaseModel):
    id: str
    kind: Literal["role", "task", "answer_preference", "project_decision", "work_rule"]
    value: str
    source_conversation_id: str
    source_text: str
    created_at: str


class MemorySuggestionFailureResponse(BaseModel):
    job_id: str
    reason_code: str
    attempts: int
    failed_at: str


def register_memory_routes(
    app: FastAPI,
    current_subject: Callable,
    record_event: Callable[[Request, Subject, str, str, str, str], None],
) -> None:
    """Install the existing routes without changing auth or store ownership."""

    @app.get("/api/v1/me/memories", response_model=list[MemoryResponse])
    def list_memories(request: Request, response: Response,
                      subject: Subject = Depends(current_subject)):
        response.headers["Cache-Control"] = "no-store"
        return request.app.state.memories.list_for(subject)

    @app.get("/api/v1/me/memory-lifecycle")
    def memory_lifecycle(request: Request, response: Response,
                         subject: Subject = Depends(current_subject)):
        """Owner-only lifecycle inspection; pending reflections are never prompt rules."""
        response.headers["Cache-Control"] = "no-store"
        repository = request.app.state.memories
        active = repository.list_for(subject)
        historical = repository.list_superseded_for(subject)
        episodes = repository.list_episodes_for(subject)
        return {
            "active": [encode_memory(item, subject.user_id) for item in active],
            "superseded": [encode_memory(item, subject.user_id) for item in historical],
            "consolidated": consolidate(active),
            "reflection_candidates": reflection_candidates(episodes),
        }

    @app.get("/api/v1/me/memory-settings")
    def memory_settings(request: Request, response: Response,
                        subject: Subject = Depends(current_subject)):
        response.headers["Cache-Control"] = "no-store"
        return {"auto_suggest": request.app.state.memories.auto_suggest_enabled(subject)}

    @app.put("/api/v1/me/memory-settings")
    def update_memory_settings(body: MemorySettingsInput, request: Request, response: Response,
                               subject: Subject = Depends(current_subject)):
        request.app.state.memories.set_auto_suggest(subject, body.auto_suggest)
        record_event(request, subject, "memory.settings", "memory", "auto_suggest", "success")
        response.headers["Cache-Control"] = "no-store"
        return {"auto_suggest": body.auto_suggest}

    @app.get("/api/v1/me/memory-suggestions", response_model=list[MemorySuggestionResponse])
    def list_memory_suggestions(request: Request, response: Response,
                                subject: Subject = Depends(current_subject)):
        response.headers["Cache-Control"] = "no-store"
        return request.app.state.memories.list_suggestions(subject)

    @app.get("/api/v1/me/memory-suggestion-failures",
             response_model=list[MemorySuggestionFailureResponse])
    def list_memory_suggestion_failures(request: Request, response: Response,
                                        subject: Subject = Depends(current_subject)):
        response.headers["Cache-Control"] = "no-store"
        return request.app.state.memories.list_suggestion_failures(subject)

    @app.post("/api/v1/me/memory-suggestions/{suggestion_id}/accept", response_model=MemoryResponse)
    def accept_memory_suggestion(suggestion_id: str, body: MemoryInput, request: Request,
                                 response: Response, subject: Subject = Depends(current_subject)):
        value = body.value.strip()
        if not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise HTTPException(status_code=422, detail="INVALID_MEMORY_VALUE")
        try:
            item = request.app.state.memories.accept_suggestion(subject, suggestion_id, value)
        except ValueError as exc:
            if str(exc) != "MEMORY_SCOPE_LIMIT":
                raise
            raise HTTPException(status_code=409, detail="MEMORY_SCOPE_LIMIT") from exc
        if item is None:
            raise HTTPException(status_code=404, detail="MEMORY_SUGGESTION_NOT_FOUND")
        record_event(request, subject, "memory.suggestion.accept", "memory", item["kind"], "success")
        response.headers["Cache-Control"] = "no-store"
        return item

    @app.delete("/api/v1/me/memory-suggestions/{suggestion_id}", status_code=204)
    def reject_memory_suggestion(suggestion_id: str, request: Request,
                                 subject: Subject = Depends(current_subject)):
        if not request.app.state.memories.reject_suggestion(subject, suggestion_id):
            raise HTTPException(status_code=404, detail="MEMORY_SUGGESTION_NOT_FOUND")
        record_event(request, subject, "memory.suggestion.reject", "memory", "suggestion", "success")

    @app.put("/api/v1/me/memories/{kind}", response_model=MemoryResponse)
    def save_memory(kind: str, body: MemoryInput, request: Request, response: Response,
                    subject: Subject = Depends(current_subject)):
        if kind not in MEMORY_KINDS:
            raise HTTPException(status_code=422, detail="INVALID_MEMORY_KIND")
        value = body.value.strip()
        if not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise HTTPException(status_code=422, detail="INVALID_MEMORY_VALUE")
        try:
            item = request.app.state.memories.upsert(subject, kind, value)
        except ValueError as exc:
            if str(exc) != "MEMORY_SCOPE_LIMIT":
                raise
            raise HTTPException(status_code=409, detail="MEMORY_SCOPE_LIMIT") from exc
        record_event(request, subject, "memory.upsert", "memory", kind, "success")
        response.headers["Cache-Control"] = "no-store"
        return item

    @app.delete("/api/v1/me/memories/{kind}", status_code=204)
    def delete_memory(kind: str, request: Request, subject: Subject = Depends(current_subject)):
        if kind not in MEMORY_KINDS:
            raise HTTPException(status_code=422, detail="INVALID_MEMORY_KIND")
        request.app.state.memories.delete(subject, kind)
        record_event(request, subject, "memory.delete", "memory", kind, "success")

    @app.delete("/api/v1/me/memories/{kind}/{memory_id}", status_code=204)
    def delete_scoped_memory(kind: str, memory_id: str, request: Request,
                             subject: Subject = Depends(current_subject)):
        if kind not in SCOPED_KINDS or not re.fullmatch(r"[0-9a-f]{32}", memory_id):
            raise HTTPException(status_code=422, detail="INVALID_MEMORY_ID")
        if not request.app.state.memories.delete_scoped(subject, kind, memory_id):
            raise HTTPException(status_code=404, detail="MEMORY_NOT_FOUND")
        record_event(request, subject, "memory.delete", "memory", kind, "success")

    @app.get("/api/v1/me/memory-episodes", response_model=list[MemoryEpisodeResponse])
    def list_memory_episodes(request: Request, response: Response,
                             subject: Subject = Depends(current_subject)):
        response.headers["Cache-Control"] = "no-store"
        return request.app.state.memories.list_episodes_for(subject)

    @app.delete("/api/v1/me/memory-episodes/{episode_id}", status_code=204)
    def delete_memory_episode(episode_id: str, request: Request,
                              subject: Subject = Depends(current_subject)):
        if not re.fullmatch(r"[0-9a-f]{32}", episode_id):
            raise HTTPException(status_code=422, detail="INVALID_EPISODE_ID")
        if not request.app.state.memories.delete_episode(subject, episode_id):
            raise HTTPException(status_code=404, detail="MEMORY_EPISODE_NOT_FOUND")
        record_event(request, subject, "memory.episode.delete", "memory", "episode", "success")
