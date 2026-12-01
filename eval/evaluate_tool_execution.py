"""One-pass HTTP tool execution smoke test on isolated demo repositories."""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

# Importing app.api.main initializes its default app. Keep this disposable
# evaluation process on local SQLite before that import occurs.
os.environ["MEMORY_BACKEND"] = "sqlite"
os.environ["CONVERSATION_BACKEND"] = "sqlite"

from app.api.artifacts import ArtifactRepository
from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.collaboration import OpenAICollaborationModel
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.documents import DocumentRepository
from app.api.main import create_app
from app.llm.client import MODEL_NAME
from app.security.policy import Classification, Subject


HERE = Path(__file__).resolve().parent


class MeteredModel:
    def __init__(self):
        self.model = OpenAICollaborationModel()
        self.calls = []
        self.last_usage = None

    def complete(self, stage, payload):
        started = time.monotonic()
        try:
            return self.model.complete(stage, payload)
        finally:
            self.last_usage = self.model.last_usage
            self.calls.append({"stage": stage,
                               "elapsed_ms": round((time.monotonic() - started) * 1000),
                               "input_tokens": (self.last_usage or {}).get("input_tokens"),
                               "output_tokens": (self.last_usage or {}).get("output_tokens")})


def evaluate():
    subject = Subject("tool-eval-employee", "demo-org", frozenset({"general"}),
                      Classification.INTERNAL)
    auth = LocalAuth([LocalAccount("tool-eval", hash_password("local-only-password"), subject)])
    documents = DocumentRepository(":memory:", seed_demo=True)
    artifacts = ArtifactRepository(":memory:")
    runs = CollaborationRunRepository(":memory:")
    model = MeteredModel()
    try:
        with patch.dict(os.environ, {"MEMORY_BACKEND": "sqlite",
                                     "CONVERSATION_BACKEND": "sqlite"}):
            client = TestClient(create_app(auth, documents, artifacts=artifacts,
                                           collaboration_runs=runs,
                                           collaboration_model=model))
        token = client.post("/api/v1/auth/login", json={
            "username": "tool-eval", "password": "local-only-password"}).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        tasks = [
            {"id": "knowledge", "question": "差旅制度的审批流程是什么？",
             "selected_document_ids": ["1"]},
            {"id": "calculate", "question": "计算 18 除以 3。"},
            {"id": "ppt_draft", "question": "制作差旅制度 PPT",
             "selected_document_ids": ["1"], "tool": "create_artifact_draft",
             "arguments": {"kind": "pptx", "title": "差旅制度汇报", "goal": "说明审批流程",
                           "headings": ["审批流程"], "theme": "brief"}},
            {"id": "file_edit", "question": "把选中文件的审批说明改得更清楚",
             "source_document_id": "1", "tool": "propose_file_edit",
             "arguments": {"instruction": "把选中文件的审批说明改得更清楚"}},
        ]
        source_version = documents.get_visible(subject, "1").version
        results = []
        for case in tasks:
            body = {key: value for key, value in case.items() if key != "id"}
            body["request_id"] = "live-tool-" + case["id"]
            before = len(model.calls)
            started = time.monotonic()
            response = client.post("/api/v1/agent/tool-tasks", headers=headers, json=body)
            elapsed = round((time.monotonic() - started) * 1000)
            result = response.json()
            calls = model.calls[before:]
            row = {"id": case["id"], "http_status": response.status_code,
                   "tool": result.get("tool"), "status": result.get("status"),
                   "error_code": result.get("error_code"),
                   "requires_confirmation": result.get("requires_confirmation"),
                   "elapsed_ms": elapsed, "model_stages": [call["stage"] for call in calls],
                   "reported_input_tokens": sum(call["input_tokens"] or 0 for call in calls),
                   "reported_output_tokens": sum(call["output_tokens"] or 0 for call in calls)}
            if case["id"] in ("ppt_draft", "file_edit") and result.get("status") == "completed":
                before_replay = len(model.calls)
                replay = client.post("/api/v1/agent/tool-tasks", headers=headers, json=body).json()
                row["replay_without_model"] = len(model.calls) == before_replay
                row["replayed"] = replay.get("data", {}).get("replayed") is True
                if case["id"] == "ppt_draft":
                    item = artifacts.get(subject, result["data"]["artifact_id"], documents)
                    row["draft_pending_with_ai_text"] = bool(item and item["status"] == "pending"
                                                             and item["section_drafts"][0].get("ai_text"))
                else:
                    row["proposal_pending"] = result["data"]["proposal"]["status"] == "pending"
            results.append(row)
        return {"model": MODEL_NAME, "source_version_unchanged":
                documents.get_visible(subject, "1").version == source_version,
                "results": results}
    finally:
        runs.close()
        artifacts._db.close()
        documents.close()


if __name__ == "__main__":
    report = evaluate()
    (HERE / "tool_execution_live_2026_11_24.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
