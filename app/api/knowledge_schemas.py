"""Shared request and response contracts for knowledge-answer endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    area: str | None = None


class Citation(BaseModel):
    document_id: str
    title: str
    version: str
    location: str
    excerpt: str | None = None


class AnswerResponse(BaseModel):
    status: str
    paragraphs: list[str]
    citations: list[Citation]
    document_requested: bool = False
    edit: dict | None = None
    target_artifact_id: str | None = None
    target_artifact_token: str | None = None
    target_document_id: str | None = None
    target_document_version: str | None = None
    target_documents: list[dict[str, str]] = Field(default_factory=list)
    clarification: dict | None = None
    created_artifact_id: str | None = None
    created_artifact_token: str | None = None
    created_artifact_title: str | None = None


class ReactResponse(AnswerResponse):
    trace: list[dict]
    model_calls: int
    tool_calls: int
    error_code: str | None = None


class AgentToolTaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=2, max_length=1000)
    request_id: str = Field(min_length=8, max_length=80)
    selected_document_ids: list[str] = Field(default_factory=list, max_length=10)
    source_document_id: str | None = Field(default=None, min_length=1, max_length=80)
    artifact_id: str | None = Field(default=None, min_length=1, max_length=80)
    tool: str | None = Field(default=None, min_length=1, max_length=80)
    arguments: dict | None = None


class WorkflowRunResponse(BaseModel):
    id: str
    status: str
