"""Internal pgvector query and single-writer outbox service.

Only the authenticated API can reach this Compose-internal service. The API
still performs the authoritative source, version and ACL check on every hit.
"""

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from app.api.documents import DocumentRepository
from app.api.pg_hybrid_search import PgHybridSearch
from app.api.shadow_sync import drain_index_outbox
from app.security.policy import Classification, Subject, UserRole


MODEL_REVISION = "1d2363c5de6ce9ba9c890c8e23a4c72dce540ca8"
logger = logging.getLogger(__name__)


class CandidateRequest(BaseModel):
    user_id: str = Field(min_length=1)
    org_id: str = Field(min_length=1)
    department_ids: list[str] = Field(max_length=100)
    clearance: Classification
    role: UserRole
    active: bool
    question: str = Field(min_length=2, max_length=1000)
    area: str | None = None
    document_ids: list[str] | None = Field(default=None, max_length=10)


def create_retrieval_app() -> FastAPI:
    lock = threading.RLock()
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        source = Path(os.environ["RETRIEVAL_SOURCE_SQLITE"])
        if not source.is_file():
            raise RuntimeError("Retrieval source SQLite is missing")
        repository = DocumentRepository(source, record_index_events=True)
        pg = PgHybridSearch(os.environ["RETRIEVAL_DATABASE_URL"])
        try:
            encoder = SentenceTransformer("BAAI/bge-small-zh", revision=MODEL_REVISION,
                                          local_files_only=True)
            pg.initialize()
            pg.bind_source(repository.index_source_id, MODEL_REVISION,
                           rebuild=os.getenv("RETRIEVAL_REBUILD", "false").lower() == "true")
            if os.getenv("RETRIEVAL_REBUILD", "false").lower() == "true":
                repository.queue_index_rebuild()
            app.state.repository = repository
            app.state.pg = pg
            app.state.encoder = encoder

            def consume() -> None:
                while not stop.is_set():
                    try:
                        with lock:
                            counts = drain_index_outbox(repository, pg, encoder)
                        if any(counts.values()):
                            logger.info("Retrieval index sync counts=%s", counts)
                    except Exception as exc:
                        logger.warning("Retrieval index sync failed error_type=%s", type(exc).__name__)
                    stop.wait(2)

            worker = threading.Thread(target=consume, name="retrieval-outbox", daemon=True)
            worker.start()
            yield
        finally:
            stop.set()
            if "worker" in locals():
                worker.join(timeout=5)
            pg.close()
            repository.close()

    app = FastAPI(title="Internal Retrieval", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/candidates")
    def candidates(body: CandidateRequest):
        subject = Subject(body.user_id, body.org_id, frozenset(body.department_ids),
                          body.clearance, active=body.active, role=body.role)
        try:
            with lock:
                vector = app.state.encoder.encode(body.question,
                    normalize_embeddings=True, show_progress_bar=False)
                rows = app.state.pg.search(subject, body.question, vector,
                                           area=body.area, limit=50 if body.document_ids else 12,
                                           document_ids=body.document_ids)
            return {"candidates": rows}
        except Exception as exc:
            logger.warning("Retrieval query failed error_type=%s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="RETRIEVAL_UNAVAILABLE") from exc

    return app


app = create_retrieval_app()
