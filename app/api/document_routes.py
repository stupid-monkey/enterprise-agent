"""Document catalog HTTP models, projection, and authenticated routes."""

import re
from typing import Callable
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel

from app.api.content import MAX_UPLOAD_BYTES, extract_text
from app.api.documents import DocumentRecord, OriginalVersionChanged
from app.security.policy import ResourceAction, Subject, UserRole, Visibility


class DocumentSummary(BaseModel):
    id: str
    title: str
    type: str
    area: str
    visibility: str
    version: str
    date: str
    owner: str
    has_original: bool


class DocumentDetail(DocumentSummary):
    page: str
    excerpt: str


class DocumentPreview(DocumentDetail):
    preview_text: str
    truncated: bool


class ModelUseApprovalRequest(BaseModel):
    version: str


def document_summary(record: DocumentRecord) -> DocumentSummary:
    visibility = {
        "organization": "内部公开", "department": "部门受限", "allowlist": "机密",
    }[record.policy.visibility.value]
    return DocumentSummary(
        id=record.document_id, title=record.title, type=record.file_type,
        area=record.area, visibility=visibility, version=record.version,
        date=record.updated_at, owner=record.owner, has_original=record.has_original,
    )


def register_document_routes(
    app: FastAPI,
    current_subject: Callable,
    record_event: Callable[[Request, Subject, str, str, str, str], None],
) -> None:
    """Keep URL registration order and server-side ACL checks unchanged."""
    @app.get("/api/v1/documents", response_model=list[DocumentSummary])
    def list_documents(request: Request, subject: Subject = Depends(current_subject)):
        return [document_summary(item) for item in request.app.state.documents.list_visible(subject)]

    @app.get("/api/v1/documents/{document_id}", response_model=DocumentDetail)
    def get_document(document_id: str, request: Request, subject: Subject = Depends(current_subject)):
        record = request.app.state.documents.get_visible(subject, document_id)
        if record is None:
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        return DocumentDetail(**document_summary(record).model_dump(), page=record.location, excerpt=record.excerpt)

    @app.get("/api/v1/documents/{document_id}/preview", response_model=DocumentPreview)
    def preview_document(document_id: str, request: Request, response: Response,
                         subject: Subject = Depends(current_subject)):
        source = request.app.state.documents.text_for(subject, document_id, ResourceAction.READ)
        if source is None:
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record, text = source
        response.headers["Cache-Control"] = "private, no-store"
        return DocumentPreview(**document_summary(record).model_dump(), page=record.location,
                               excerpt=record.excerpt, preview_text=text[:6000], truncated=len(text) > 6000)

    @app.get("/api/v1/documents/{document_id}/original")
    def download_document_original(document_id: str, request: Request, version: str | None = None,
                                   subject: Subject = Depends(current_subject)):
        try:
            original = request.app.state.documents.original_for(subject, document_id, version)
        except OriginalVersionChanged as exc:
            record_event(request, subject, "document.original.download", "document", document_id, "denied")
            raise HTTPException(status_code=409, detail="DOCUMENT_VERSION_CHANGED") from exc
        if original is None:
            record_event(request, subject, "document.original.download", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        filename, file_type, content = original
        safe_name = re.split(r"[/\\]", filename)[-1]
        safe_name = re.sub(r"[\x00-\x1f\x7f<>:\"|?*]", "_", safe_name).strip(" .")
        extensions = {"PDF": "pdf", "DOCX": "docx", "PPTX": "pptx", "TXT": "txt", "MD": "md"}
        extension = extensions[file_type]
        if not safe_name.lower().endswith(f".{extension}"):
            safe_name = f"document-{document_id}.{extension}"
        media_types = {
            "PDF": "application/pdf",
            "DOCX": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "PPTX": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "TXT": "text/plain; charset=utf-8",
            "MD": "text/markdown; charset=utf-8",
        }
        record_event(request, subject, "document.original.download", "document", document_id, "success")
        return Response(content, media_type=media_types[file_type], headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(safe_name, safe='')}",
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.post("/api/v1/documents/upload", status_code=201)
    async def upload_document(request: Request, file: UploadFile = File(...), title: str = Form(...),
                              area: str = Form(...), visibility: str = Form(...),
                              subject: Subject = Depends(current_subject)):
        if subject.role not in (UserRole.DEPARTMENT_MANAGER, UserRole.KNOWLEDGE_ADMIN):
            raise HTTPException(status_code=403, detail="FORBIDDEN")
        if not title.strip() or len(title) > 120 or area not in ("制度规范", "产品资料", "项目空间"):
            raise HTTPException(status_code=422, detail="INVALID_METADATA")
        try:
            scope = {"内部公开": Visibility.ORGANIZATION, "部门受限": Visibility.DEPARTMENT,
                     "机密": Visibility.ALLOWLIST}[visibility]
        except KeyError as exc:
            raise HTTPException(status_code=422, detail="INVALID_METADATA") from exc
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            file_type, text = extract_text(file.filename or "", content)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        document_id = request.app.state.documents.create_upload(
            subject, title=title.strip(), filename=file.filename or "", file_type=file_type,
            area=area, visibility=scope, content=content, extracted_text=text,
        )
        record_event(request, subject, "document.upload", "document", document_id, "success")
        return {"id": document_id, "status": "review"}

    @app.get("/api/v1/documents/pending/review", response_model=list[DocumentSummary])
    def pending_documents(request: Request, subject: Subject = Depends(current_subject)):
        return [document_summary(item) for item in request.app.state.documents.list_pending(subject)]

    @app.post("/api/v1/documents/{document_id}/publish", status_code=204)
    def publish_document(document_id: str, request: Request, subject: Subject = Depends(current_subject)):
        if not request.app.state.documents.publish(subject, document_id):
            record_event(request, subject, "document.publish", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record_event(request, subject, "document.publish", "document", document_id, "success")

    @app.get("/api/v1/documents/{document_id}/model-use")
    def model_use_status(document_id: str, request: Request,
                         subject: Subject = Depends(current_subject)):
        status = request.app.state.documents.model_use_status(subject, document_id)
        if status is None:
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        return status

    @app.post("/api/v1/documents/{document_id}/model-use/approve", status_code=204)
    def approve_model_use(document_id: str, body: ModelUseApprovalRequest,
                          request: Request, subject: Subject = Depends(current_subject)):
        try:
            approved = request.app.state.documents.approve_model_use(
                subject, document_id, body.version)
        except OriginalVersionChanged as exc:
            raise HTTPException(status_code=409, detail="DOCUMENT_VERSION_CHANGED") from exc
        if not approved:
            record_event(request, subject, "document.model_use.approve", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record_event(request, subject, "document.model_use.approve", "document", document_id, "success")

    @app.post("/api/v1/documents/{document_id}/model-use/revoke", status_code=204)
    def revoke_model_use(document_id: str, body: ModelUseApprovalRequest,
                         request: Request, subject: Subject = Depends(current_subject)):
        try:
            revoked = request.app.state.documents.revoke_model_use(
                subject, document_id, body.version)
        except OriginalVersionChanged as exc:
            raise HTTPException(status_code=409, detail="DOCUMENT_VERSION_CHANGED") from exc
        if not revoked:
            record_event(request, subject, "document.model_use.revoke", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record_event(request, subject, "document.model_use.revoke", "document", document_id, "success")

    @app.post("/api/v1/documents/{document_id}/versions", status_code=201)
    async def upload_document_version(document_id: str, request: Request, file: UploadFile = File(...),
                                      subject: Subject = Depends(current_subject)):
        if not request.app.state.documents.can_submit_revision(subject, document_id):
            record_event(request, subject, "document.version.upload", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            file_type, text = extract_text(file.filename or "", content)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            version = request.app.state.documents.create_revision(
                subject, document_id, filename=file.filename or "", file_type=file_type,
                content=content, extracted_text=text,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if version is None:
            record_event(request, subject, "document.version.upload", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record_event(request, subject, "document.version.upload", "document", document_id, "success")
        return {"id": document_id, "version": version, "status": "review"}

    @app.get("/api/v1/documents/versions/pending")
    def pending_document_versions(request: Request, subject: Subject = Depends(current_subject)):
        return request.app.state.documents.list_pending_revisions(subject)

    @app.post("/api/v1/documents/{document_id}/versions/publish", status_code=204)
    def publish_document_version(document_id: str, request: Request, subject: Subject = Depends(current_subject)):
        version = request.app.state.documents.publish_revision(subject, document_id)
        if version is None:
            record_event(request, subject, "document.version.publish", "document", document_id, "denied")
            raise HTTPException(status_code=404, detail="DOCUMENT_NOT_FOUND")
        record_event(request, subject, "document.version.publish", "document", document_id, "success")
