"""The model selects tools, while the server owns source and write scope."""

import os
import sqlite3
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent.tool_registry import ToolScope, run_tool_task, tool_specs
from app.api.artifacts import ArtifactRepository
from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.documents import DocumentRepository
from app.api.main import create_app
from app.security.policy import Classification, Subject


EMPLOYEE = Subject("employee-001", "demo-org", frozenset({"general"}), Classification.INTERNAL)


class ToolModel:
    def __init__(self, choice):
        self.choice = choice
        self.calls = []

    def complete(self, stage, payload):
        self.calls.append((stage, payload))
        if stage == "tool_router":
            return self.choice
        if stage == "knowledge":
            if "evidence_sections" in payload:
                return {"source_quote_indices": [[0 for _ in section]
                                                 for section in payload["candidate_spans"]]}
            return {"quote_indices": [0 for _ in payload["candidate_spans"]]}
        if stage == "document":
            return {"drafts": ["依据资料：" + quote[:100]
                               for quote in payload["quotes"]]}
        if stage == "artifact_edit":
            return {"section_index": 0, "revised_text": "根据制度，先经部门负责人审批。",
                    "source_quote": payload["sections"][0]["evidence_text"][:30]}
        raise AssertionError(stage)


class AgentToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.documents = DocumentRepository(":memory:", seed_demo=True)
        self.artifacts = ArtifactRepository(":memory:")
        self.runs = CollaborationRunRepository(":memory:")
        self.model = ToolModel({"tool": "search_knowledge",
                                "arguments": {"query": "差旅报销审批流程"}})
        auth = LocalAuth([LocalAccount("employee", hash_password("password"), EMPLOYEE)])
        with patch.dict(os.environ, {"MEMORY_BACKEND": "sqlite",
                                     "CONVERSATION_BACKEND": "sqlite"}):
            self.client = TestClient(create_app(
                auth, self.documents, artifacts=self.artifacts,
                collaboration_runs=self.runs, collaboration_model=self.model))
        token = self.client.post("/api/v1/auth/login", json={
            "username": "employee", "password": "password"}).json()["access_token"]
        self.headers = {"Authorization": f"Bearer {token}"}

    def tearDown(self):
        self.runs.close()
        self.artifacts._db.close()
        self.documents.close()

    def run_task(self, **overrides):
        body = {"question": "请根据差旅制度回答审批流程", "request_id": "tool-task-001"}
        body.update(overrides)
        return self.client.post("/api/v1/agent/tool-tasks", headers=self.headers, json=body)

    def test_catalog_is_small_and_schema_forbids_extra_parameters(self):
        specs = tool_specs(ToolScope(("1",))) + tool_specs(ToolScope(source_document_id="1"))[-1:]
        self.assertEqual([item["name"] for item in specs], [
            "search_knowledge", "calculate", "create_artifact_draft", "propose_file_edit"])
        for item in specs:
            self.assertTrue(item["description"])
            self.assertEqual(item["parameters"]["additionalProperties"], False)
            self.assertTrue(item["parameters"]["properties"])

    def test_auth_and_selected_document_scope(self):
        self.assertEqual(self.client.post("/api/v1/agent/tool-tasks", json={
            "question": "差旅报销流程", "request_id": "tool-task-001"}).status_code, 401)
        scoped = self.run_task(selected_document_ids=["1"]).json()
        self.assertEqual(scoped["status"], "completed")
        self.assertEqual({entry["document_id"] for entry in scoped["data"]["evidence"]}, {"1"})
        self.model.calls.clear()
        denied = self.run_task(selected_document_ids=["3"]).json()
        self.assertEqual(denied["error_code"], "SOURCE_NOT_ALLOWED")
        self.assertEqual(self.model.calls, [])

    def test_selected_edit_source_limits_search_to_that_file(self):
        with patch.object(self.documents, "search_visible", wraps=self.documents.search_visible) as search:
            result = self.run_task(source_document_id="1").json()
        self.assertEqual(result["tool"], "search_knowledge")
        self.assertEqual(search.call_args.kwargs["document_ids"], frozenset({"1"}))

    def test_selected_artifact_search_reads_draft_not_source_corpus(self):
        artifact = self.artifacts.create(
            EMPLOYEE, self.documents, kind="docx", title="差旅草稿",
            goal="说明审批流程", source_ids=["1"], outline=["审批流程"])
        self.model.choice = {"tool": "search_knowledge",
                             "arguments": {"query": "审批流程"}}
        with patch.object(self.documents, "search_visible", side_effect=AssertionError(
                "must not search source corpus")):
            result = self.run_task(artifact_id=artifact["id"]).json()
        self.assertEqual(result["status"], "completed")
        evidence = result["data"]["evidence"]
        self.assertEqual(evidence[0]["resource_type"], "artifact")
        self.assertEqual(evidence[0]["artifact_id"], artifact["id"])
        self.assertNotIn("document_id", evidence[0])

    def test_existing_edit_proposal_table_migrates(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artifacts.sqlite3"
            db = sqlite3.connect(path)
            try:
                db.execute("""CREATE TABLE artifact_edit_proposals (
                    id TEXT PRIMARY KEY, org_id TEXT NOT NULL, owner_id TEXT NOT NULL,
                    artifact_id TEXT NOT NULL, draft_token TEXT NOT NULL,
                    section_index INTEGER NOT NULL, before_text TEXT NOT NULL,
                    revised_text TEXT NOT NULL, source_quote TEXT NOT NULL,
                    instruction TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending')""")
                db.commit()
            finally:
                db.close()
            migrated = ArtifactRepository(path)
            try:
                columns = {row["name"] for row in migrated._db.execute(
                    "PRAGMA table_info(artifact_edit_proposals)")}
                self.assertTrue({"tool_request_id", "tool_input_hash"} <= columns)
                indexes = {row["name"] for row in migrated._db.execute(
                    "PRAGMA index_list(artifact_edit_proposals)")}
                self.assertIn("artifact_edit_tool_request", indexes)
            finally:
                migrated._db.close()

    def test_unknown_tool_and_invalid_arguments_never_execute(self):
        self.model.choice = {"tool": "create_artifact_draft", "arguments": {"kind": "pptx"}}
        self.assertEqual(self.run_task().json()["error_code"], "TOOL_NOT_ALLOWED")
        self.model.choice = {"tool": "calculate", "arguments": {
            "a": 1, "b": 2, "operation": "add", "document_id": "3"}}
        self.assertEqual(self.run_task().json()["error_code"], "INVALID_TOOL_ARGUMENTS")
        self.assertEqual(self.artifacts.list_for(EMPLOYEE, self.documents), [])

    def test_request_rejects_extra_fields_and_mixed_file_scopes(self):
        self.assertEqual(self.run_task(document_id="3").status_code, 422)
        result = self.run_task(selected_document_ids=["1"],
                               source_document_id="1").json()
        self.assertEqual(result["code"], "INVALID_TOOL_SCOPE")

    def test_explicit_docx_request_rejects_pptx_choice(self):
        self.model.choice = {"tool": "create_artifact_draft", "arguments": {
            "kind": "pptx", "title": "差旅制度", "goal": "解释审批流程",
            "headings": ["审批流程"], "theme": "brief"}}
        result = self.run_task(question="制作差旅制度 Word 文档",
                               selected_document_ids=["1"]).json()
        self.assertEqual(result["error_code"], "ARTIFACT_KIND_MISMATCH")
        self.assertEqual(self.artifacts.list_for(EMPLOYEE, self.documents), [])

    def test_blank_artifact_metadata_cannot_create_draft(self):
        result = self.run_task(
            question="制作差旅制度 PPT", selected_document_ids=["1"],
            tool="create_artifact_draft", arguments={
                "kind": "pptx", "title": "  ", "goal": "说明审批流程",
                "headings": ["审批流程"], "theme": "brief"}).json()
        self.assertEqual(result["error_code"], "INVALID_ARTIFACT_METADATA")
        self.assertEqual(self.artifacts.list_for(EMPLOYEE, self.documents), [])

    def test_calculator_returns_structured_finite_result(self):
        self.model.choice = {"tool": "calculate", "arguments": {
            "a": 12, "b": 3, "operation": "divide"}}
        result = self.run_task().json()
        self.assertEqual((result["tool"], result["status"], result["data"]["value"]),
                         ("calculate", "completed", 4))
        self.model.choice["arguments"]["b"] = 0
        self.assertEqual(self.run_task().json()["error_code"], "INVALID_CALCULATION")

    def test_ppt_tool_creates_reviewable_draft_without_confirmation(self):
        self.model.choice = {"tool": "create_artifact_draft", "arguments": {
            "kind": "pptx", "title": "差旅制度汇报", "goal": "解释审批流程",
            "headings": ["审批流程"], "theme": "brief"}}
        result = self.run_task(question="根据选中资料制作差旅制度 PPT",
                               selected_document_ids=["1"]).json()
        self.assertEqual((result["tool"], result["status"], result["data"]["kind"]),
                         ("create_artifact_draft", "completed", "pptx"))
        self.assertTrue(result["requires_confirmation"])
        item = self.artifacts.get(EMPLOYEE, result["data"]["artifact_id"], self.documents)
        self.assertEqual(item["status"], "pending")
        self.assertTrue(item["section_drafts"][0]["ai_text"])
        self.assertEqual(item["source_ids"], ["1"])
        self.model.calls.clear()
        replay = self.run_task(question="根据选中资料制作差旅制度 PPT",
                               selected_document_ids=["1"]).json()
        self.assertEqual(replay["data"]["artifact_id"], item["id"])
        self.assertTrue(replay["data"]["replayed"])
        self.assertEqual(self.model.calls, [])
        conflict = self.run_task(question="根据选中资料制作另一份 PPT",
                                 selected_document_ids=["1"]).json()
        self.assertEqual(conflict["error_code"], "REQUEST_ID_CONFLICT")

    def test_explicit_ppt_tool_uses_same_executor_without_router(self):
        arguments = {"kind": "pptx", "title": "差旅制度汇报", "goal": "部门例会",
                     "headings": ["审批流程"], "theme": "strategy"}
        result = self.run_task(question="制作差旅制度 PPT",
                               selected_document_ids=["1"],
                               tool="create_artifact_draft",
                               arguments=arguments).json()
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["requires_confirmation"])
        self.assertFalse(any(stage == "tool_router" for stage, _ in self.model.calls))
        item = self.artifacts.get(EMPLOYEE, result["data"]["artifact_id"], self.documents)
        self.assertEqual((item["theme"], item["status"]), ("strategy", "pending"))
        self.model.calls.clear()
        replay = self.run_task(question="制作差旅制度 PPT",
                               selected_document_ids=["1"],
                               tool="create_artifact_draft",
                               arguments=arguments).json()
        self.assertEqual(replay["data"]["artifact_id"], item["id"])
        self.assertEqual(self.model.calls, [])
        changed = self.run_task(question="制作差旅制度 PPT",
                                selected_document_ids=["1"],
                                tool="create_artifact_draft",
                                arguments={**arguments, "title": "新的标题"}).json()
        self.assertEqual(changed["error_code"], "REQUEST_ID_CONFLICT")

    def test_concurrent_same_request_creates_one_draft(self):
        arguments = {"kind": "docx", "title": "差旅流程", "goal": "说明差旅审批",
                     "headings": ["审批流程"], "theme": "brief"}
        original = self.model.complete

        def slow(stage, payload):
            if stage == "knowledge":
                time.sleep(0.05)
            return original(stage, payload)

        self.model.complete = slow

        def invoke():
            return run_tool_task(
                "制作差旅流程 Word 文档", ToolScope(("1",)), EMPLOYEE,
                self.documents, self.artifacts, self.runs, self.model,
                "same-request-001", selection={"tool": "create_artifact_draft",
                                               "arguments": arguments})

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: invoke(), range(2)))
        self.assertEqual({result["status"] for result in results}, {"completed"})
        self.assertEqual(len({result["data"]["artifact_id"] for result in results}), 1)
        self.assertEqual(sum(bool(result["data"].get("replayed")) for result in results), 1)
        self.assertEqual(sum(stage == "knowledge" for stage, _ in self.model.calls), 1)

    def test_persistent_lease_blocks_second_router_until_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "leased-artifacts.sqlite3"
            first_repo = ArtifactRepository(path)
            second_repo = ArtifactRepository(path)
            entered = Event()
            release = Event()
            self.model.choice = {"tool": "create_artifact_draft", "arguments": {
                "kind": "docx", "title": "差旅流程", "goal": "说明差旅审批",
                "headings": ["审批流程"], "theme": "brief"}}
            original = self.model.complete

            def paused_router(stage, payload):
                if stage == "tool_router":
                    entered.set()
                    if not release.wait(timeout=5):
                        raise TimeoutError("router test timed out")
                return original(stage, payload)

            self.model.complete = paused_router

            def invoke(repository):
                return run_tool_task("制作差旅流程 Word 文档", ToolScope(("1",)),
                                     EMPLOYEE, self.documents, repository, self.runs,
                                     self.model, "leased-request-001")

            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(invoke, first_repo)
                    self.assertTrue(entered.wait(timeout=5))
                    waiting = pool.submit(invoke, second_repo).result(timeout=5)
                    self.assertEqual(waiting["status"], "in_progress")
                    self.assertEqual(sum(stage == "tool_router" for stage, _ in self.model.calls), 0)
                    release.set()
                    created = first.result(timeout=10)
                replay = invoke(second_repo)
                self.assertEqual(created["status"], "completed")
                self.assertEqual(replay["data"]["artifact_id"], created["data"]["artifact_id"])
                self.assertTrue(replay["data"]["replayed"])
                self.assertEqual(sum(stage == "tool_router" for stage, _ in self.model.calls), 1)
            finally:
                release.set()
                first_repo._db.close()
                second_repo._db.close()

    def test_expired_lease_can_be_reclaimed_and_old_owner_cannot_finish(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "leases.sqlite3"
            first = ArtifactRepository(path)
            second = ArtifactRepository(path)
            try:
                state, old_token = first.claim_tool_request(
                    EMPLOYEE, "expired-request-001", "same-input", lease_seconds=0.05)
                self.assertEqual(state, "claimed")
                self.assertEqual(second.claim_tool_request(
                    EMPLOYEE, "expired-request-001", "different-input")[0], "conflict")
                self.assertEqual(second.claim_tool_request(
                    EMPLOYEE, "expired-request-001", "same-input")[0], "in_progress")
                time.sleep(0.06)
                state, new_token = second.claim_tool_request(
                    EMPLOYEE, "expired-request-001", "same-input")
                self.assertEqual(state, "claimed")
                self.assertFalse(first.finish_tool_request(
                    EMPLOYEE, "expired-request-001", old_token))
                self.assertTrue(second.finish_tool_request(
                    EMPLOYEE, "expired-request-001", new_token))
                self.assertEqual(first.claim_tool_request(
                    EMPLOYEE, "expired-request-001", "same-input")[0], "complete")
            finally:
                first._db.close()
                second._db.close()

    def test_explicit_ppt_request_rejects_wrong_file_type(self):
        self.model.choice = {"tool": "create_artifact_draft", "arguments": {
            "kind": "docx", "title": "差旅制度", "goal": "解释审批流程",
            "headings": ["审批流程"], "theme": "brief"}}
        result = self.run_task(question="制作差旅制度 PPT", selected_document_ids=["1"]).json()
        self.assertEqual(result["error_code"], "ARTIFACT_KIND_MISMATCH")
        self.assertEqual(self.artifacts.list_for(EMPLOYEE, self.documents), [])

    def test_revocation_during_routing_blocks_draft_execution(self):
        self.model.choice = {"tool": "create_artifact_draft", "arguments": {
            "kind": "docx", "title": "差旅制度", "goal": "解释审批流程",
            "headings": ["审批流程"], "theme": "brief"}}
        original = self.model.complete

        def revoke(stage, payload):
            result = original(stage, payload)
            if stage == "tool_router":
                self.documents.set_denied("demo-org", "1", EMPLOYEE.user_id, True)
            return result

        self.model.complete = revoke
        result = self.run_task(question="制作差旅制度文档", selected_document_ids=["1"]).json()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_code"], "SOURCE_NOT_ALLOWED")
        self.assertEqual(self.artifacts.list_for(EMPLOYEE, self.documents), [])

    def test_edit_tool_only_proposes_change_to_selected_file(self):
        self.model.choice = {"tool": "propose_file_edit", "arguments": {
            "instruction": "把选中文件的审批说明改得更清楚"}}
        before = self.documents.get_visible(EMPLOYEE, "1").version
        result = self.run_task(question="把选中文件的审批说明改得更清楚",
                               source_document_id="1").json()
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["requires_confirmation"])
        self.assertEqual(result["data"]["proposal"]["status"], "pending")
        self.assertEqual(self.documents.get_visible(EMPLOYEE, "1").version, before)
        self.model.calls.clear()
        replay = self.run_task(question="把选中文件的审批说明改得更清楚",
                               source_document_id="1").json()
        self.assertEqual(replay["data"]["proposal"]["id"],
                         result["data"]["proposal"]["id"])
        self.assertTrue(replay["data"]["replayed"])
        self.assertEqual(self.model.calls, [])
        self.model.choice["arguments"]["instruction"] = "删除所有内容"
        mismatch = self.run_task(question="把选中文件的审批说明改得更清楚",
                                 source_document_id="1", request_id="tool-task-002").json()
        self.assertEqual(mismatch["error_code"], "INSTRUCTION_MISMATCH")


if __name__ == "__main__":
    unittest.main()
