"""Conversation ownership and workflow lookup routes."""

import logging

from fastapi import Depends, HTTPException, Request


logger = logging.getLogger(__name__)


def register_conversation_routes(app, current_subject, record_event, runs_repository,
                                 conversation_summary, conversation_detail):
    @app.get("/api/v1/conversations", response_model=list[conversation_summary])
    def list_conversations(request: Request, subject=Depends(current_subject)):
        return request.app.state.conversations.list_for(subject)

    @app.get("/api/v1/conversations/{conversation_id}", response_model=conversation_detail)
    def get_conversation(conversation_id: str, request: Request, subject=Depends(current_subject)):
        detail = request.app.state.conversations.get(
            subject, conversation_id, request.app.state.documents, request.app.state.artifacts)
        if detail is None:
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        return detail

    @app.delete("/api/v1/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str, request: Request,
                            subject=Depends(current_subject)):
        if not request.app.state.conversations.delete(subject, conversation_id):
            raise HTTPException(status_code=404, detail="CONVERSATION_NOT_FOUND")
        if request.app.state.postgres_memory_enabled:
            try:
                request.app.state.memories.discard_conversation_suggestions(subject, conversation_id)
            except Exception:
                logger.warning("Memory source cleanup deferred to delete relay")
        else:
            request.app.state.memories.discard_conversation_suggestions(subject, conversation_id)
        record_event(request, subject, "conversation.delete", "conversation", conversation_id, "success")

    @app.get("/api/v1/conversations/workflow-runs/{run_id}")
    def conversation_workflow_run(run_id: str, request: Request,
                                  subject=Depends(current_subject)):
        if runs_repository().get(subject, run_id) is None:
            raise HTTPException(status_code=404, detail="WORKFLOW_NOT_FOUND")
        return {"conversation_id": request.app.state.conversations.conversation_for_run(subject, run_id)}
