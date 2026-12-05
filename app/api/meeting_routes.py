"""Department meeting room HTTP contract and routes."""

import os
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from app.api.meeting_minutes import MinutesInvalid, OpenAIMinutesModel, validate_minutes
from app.security.policy import Subject, UserRole


class MeetingRoomInput(BaseModel):
    department_id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=2, max_length=80)


class MeetingMemberInput(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)


class MeetingMessageInput(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def register_meeting_routes(
    app: FastAPI,
    current_subject: Callable,
    record_event: Callable[[Request, Subject, str, str, str, str], None],
) -> None:
    """Register room routes with their existing owner and membership checks."""
    @app.get("/api/v1/meeting-rooms")
    def list_meeting_rooms(request: Request, subject: Subject = Depends(current_subject)):
        return request.app.state.meeting_rooms.list_for(subject)

    @app.get("/api/v1/meeting-rooms/candidates")
    def meeting_candidates(request: Request, subject: Subject = Depends(current_subject)):
        if subject.role not in (UserRole.DEPARTMENT_MANAGER, UserRole.KNOWLEDGE_ADMIN, UserRole.SYSTEM_ADMIN):
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        return [{"user_id": account.user_id, "username": name, "role": account.role,
                 "department_ids": sorted(account.department_ids)}
                for name, account in request.app.state.auth.list_accounts()
                if account.org_id == subject.org_id and account.active]

    @app.post("/api/v1/meeting-rooms", status_code=201)
    def create_meeting_room(body: MeetingRoomInput, request: Request,
                            subject: Subject = Depends(current_subject)):
        if (subject.role not in (UserRole.DEPARTMENT_MANAGER, UserRole.KNOWLEDGE_ADMIN, UserRole.SYSTEM_ADMIN)
                or body.department_id not in subject.department_ids):
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        room = request.app.state.meeting_rooms.create(subject, body.department_id, body.title.strip())
        if room is None:
            raise HTTPException(status_code=409, detail="ROOM_ALREADY_EXISTS")
        record_event(request, subject, "meeting.create", "meeting_room", room["id"], "success")
        return room

    @app.get("/api/v1/meeting-rooms/{room_id}")
    def get_meeting_room(room_id: str, request: Request,
                         subject: Subject = Depends(current_subject)):
        room = request.app.state.meeting_rooms.get(subject, room_id)
        if room is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        names = {account.user_id: name for name, account in request.app.state.auth.list_accounts()
                 if account.org_id == subject.org_id}
        room["members"] = [member | {"username": names.get(member["user_id"], member["user_id"])}
                           for member in room["members"]]
        return room

    @app.post("/api/v1/meeting-rooms/{room_id}/members")
    def add_meeting_member(room_id: str, body: MeetingMemberInput, request: Request,
                           subject: Subject = Depends(current_subject)):
        room = request.app.state.meeting_rooms.get(subject, room_id)
        if room is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        if room["owner_id"] != subject.user_id:
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        candidates = {account.user_id for _, account in request.app.state.auth.list_accounts()
                      if account.org_id == subject.org_id and account.active}
        if body.user_id not in candidates:
            raise HTTPException(status_code=404, detail="ACCOUNT_NOT_FOUND")
        request.app.state.meeting_rooms.add_member(subject, room_id, body.user_id)
        record_event(request, subject, "meeting.invite", "meeting_room", room_id, "success")
        return get_meeting_room(room_id, request, subject)

    @app.delete("/api/v1/meeting-rooms/{room_id}/members/{user_id}", status_code=204)
    def remove_meeting_member(room_id: str, user_id: str, request: Request,
                              subject: Subject = Depends(current_subject)):
        if not request.app.state.meeting_rooms.remove_member(subject, room_id, user_id):
            raise HTTPException(status_code=404, detail="ROOM_MEMBER_NOT_FOUND")
        record_event(request, subject, "meeting.remove_member", "meeting_room", room_id, "success")
        return Response(status_code=204)

    @app.get("/api/v1/meeting-rooms/{room_id}/messages")
    def list_meeting_messages(room_id: str, request: Request,
                              after_id: int = Query(default=0, ge=0),
                              before_id: int | None = Query(default=None, ge=1),
                              subject: Subject = Depends(current_subject)):
        messages = request.app.state.meeting_rooms.messages(subject, room_id,
            after_id=after_id, before_id=before_id)
        if messages is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        return messages

    @app.post("/api/v1/meeting-rooms/{room_id}/messages", status_code=201)
    def post_meeting_message(room_id: str, body: MeetingMessageInput, request: Request,
                             subject: Subject = Depends(current_subject)):
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="INVALID_MESSAGE")
        message = request.app.state.meeting_rooms.post(subject, room_id, body.text.strip())
        if message is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        return message

    @app.post("/api/v1/meeting-rooms/{room_id}/minutes")
    def draft_meeting_minutes(room_id: str, request: Request,
                              subject: Subject = Depends(current_subject)):
        repository = request.app.state.meeting_rooms
        history = repository.messages(subject, room_id)
        if history is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        if not history:
            raise HTTPException(status_code=409, detail="MINUTES_NO_MESSAGES")
        if request.app.state.minutes_model is None and not os.getenv("OPENAI_API_KEY", "").strip():
            raise HTTPException(status_code=503, detail="MINUTES_NOT_CONFIGURED")
        # Work from the newest bounded suffix; never send a whole room history to a model.
        selected = []
        size = 0
        for message in reversed(history[-60:]):
            if size + len(message["text"]) > 16000:
                break
            selected.append(message)
            size += len(message["text"])
        selected.reverse()
        payload = [{key: message[key] for key in ("id", "sender_id", "created_at", "text")}
                   for message in selected]
        if repository.get(subject, room_id) is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        try:
            model = request.app.state.minutes_model or OpenAIMinutesModel()
            draft = validate_minutes(model.select(payload), selected)
        except MinutesInvalid as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="MINUTES_MODEL_UNAVAILABLE") from exc
        # Membership may be revoked while the model is running.
        if repository.get(subject, room_id) is None:
            raise HTTPException(status_code=404, detail="ROOM_NOT_FOUND")
        record_event(request, subject, "meeting.minutes", "meeting_room", room_id, "success")
        return {"room_id": room_id, "source_count": len(selected),
                "first_message_id": selected[0]["id"], "last_message_id": selected[-1]["id"],
                "truncated": len(selected) < len(history) or len(history) == 100,
                **draft}
