"""Version-bound human approval for sensitive document model processing."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent.react import ReactToolScope, run_react
from app.agent.reflection import ReflectionInvalid, run_reflection
from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.collaboration import CollaborationInvalid
from app.api.compound_tasks import _plan
from app.api.documents import DocumentRepository
from app.api.main import create_app
from app.security.policy import (Classification, ResourceAction, Subject,
                                 UserRole, Visibility)


MANAGER = Subject("manager-001", "demo-org", frozenset({"product"}),
                  Classification.CONFIDENTIAL, role=UserRole.DEPARTMENT_MANAGER)
EMPLOYEE = Subject("employee-001", "demo-org", frozenset({"general"}),
                   Classification.INTERNAL)
OUTSIDER = Subject("outside-001", "other-org", frozenset({"product"}),
                   Classification.RESTRICTED, role=UserRole.DEPARTMENT_MANAGER)
ADMIN = Subject("admin-001", "demo-org", frozenset({"it"}),
                Classification.RESTRICTED, role=UserRole.SYSTEM_ADMIN)


class FileModel:
    def __init__(self):
        self.calls = []
        self.after_intent = None
        self.after_supervisor = None

    def complete(self, stage, payload):
        self.calls.append(stage)
        if stage == "file_intent":
            if self.after_intent is not None:
                self.after_intent()
            return {"intent": "answer"}
        if stage == "file_answer":
            quote = payload["text"].splitlines()[0]
            return {"answer": quote, "quote": quote}
        if stage == "supervisor":
            if self.after_supervisor is not None:
                self.after_supervisor()
            return {"focus": payload["headings"]}
        raise AssertionError(stage)


class ModelUseApprovalTests(unittest.TestCase):
    def setUp(self):
        self.repo = DocumentRepository(":memory:", seed_demo=True,
                                       require_sensitive_model_approval=True)
        self.model = FileModel()
        accounts = [LocalAccount(name, hash_password("password"), subject)
                    for name, subject in (("manager", MANAGER), ("employee", EMPLOYEE),
                                          ("outsider", OUTSIDER), ("admin", ADMIN))]
        self.client = TestClient(create_app(LocalAuth(accounts), self.repo,
                                            collaboration_model=self.model))

    def tearDown(self):
        self.repo.close()

    def headers(self, name):
        token = self.client.post("/api/v1/auth/login", json={
            "username": name, "password": "password"}).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_sensitive_source_needs_explicit_version_approval_before_model_call(self):
        manager = self.headers("manager")
        employee = self.headers("employee")
        outsider = self.headers("outsider")
        admin = self.headers("admin")
        status_url = "/api/v1/documents/5/model-use"
        self.assertEqual(self.client.get(status_url, headers=manager).json(), {
            "document_id": "5", "version": "v1.4", "approval_required": True,
            "approved": False})
        self.assertEqual(self.client.get(status_url, headers=employee).status_code, 404)
        self.assertEqual(self.client.get(status_url, headers=outsider).status_code, 404)
        self.assertIsNotNone(self.repo.text_for(MANAGER, "5", ResourceAction.READ))
        self.assertIsNone(self.repo.text_for(MANAGER, "5", ResourceAction.USE_FOR_GENERATION))
        question = {"question": "请根据这份文件回答发布前检查项", "mode": "extract",
                    "source_document_id": "5"}
        blocked = self.client.post("/api/v1/conversations/answers/stream",
                                   headers=manager, json=question)
        self.assertEqual(blocked.status_code, 409)
        self.assertEqual(self.model.calls, [])
        approve = status_url + "/approve"
        self.assertEqual(self.client.post(approve, headers=employee,
                                         json={"version": "v1.4"}).status_code, 404)
        self.assertEqual(self.client.post(approve, headers=admin,
                                         json={"version": "v1.4"}).status_code, 404)
        self.assertEqual(self.client.post(approve, headers=manager,
                                         json={"version": "v0"}).status_code, 409)
        self.assertEqual(self.client.post(approve, headers=manager,
                                         json={"version": "v1.4"}).status_code, 204)
        self.assertTrue(self.repo.model_use_allowed(MANAGER, "5", "v1.4"))
        allowed = self.client.post("/api/v1/conversations/answers/stream",
                                   headers=manager, json=question)
        self.assertEqual(allowed.status_code, 200)
        self.assertIn("file_answer", self.model.calls)
        events = [json.loads(line[6:]) for line in allowed.text.splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1]["answer"]["status"], "answered")
        self.assertEqual(self.client.post(status_url + "/revoke", headers=manager,
                                         json={"version": "v1.4"}).status_code, 204)
        self.assertFalse(self.repo.model_use_allowed(MANAGER, "5", "v1.4"))
        audit = self.client.get("/api/v1/admin/audit-events", headers=admin).json()
        outcomes = {(event["action"], event["outcome"]) for event in audit}
        self.assertIn(("document.model_use.approve", "success"), outcomes)
        self.assertIn(("document.model_use.revoke", "success"), outcomes)
        self.assertNotIn("发布前需检查", str(audit))

    def test_approval_is_persistent_and_expires_on_new_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.sqlite3"
            repo = DocumentRepository(path, require_sensitive_model_approval=True)
            try:
                document_id = repo.create_upload(
                    MANAGER, title="机密项目计划", filename="plan.txt", file_type="TXT",
                    area="项目空间", visibility=Visibility.ALLOWLIST,
                    content="第一版计划。".encode(), extracted_text="第一版计划。")
                self.assertTrue(repo.publish(MANAGER, document_id))
                self.assertFalse(repo.model_use_allowed(MANAGER, document_id, "v1.0"))
                self.assertTrue(repo.approve_model_use(MANAGER, document_id, "v1.0"))
            finally:
                repo.close()
            reopened = DocumentRepository(path, require_sensitive_model_approval=True)
            try:
                self.assertTrue(reopened.model_use_allowed(MANAGER, document_id, "v1.0"))
                self.assertIsNotNone(reopened.create_revision(
                    MANAGER, document_id, filename="plan-v2.txt", file_type="TXT",
                    content="第二版计划。".encode(), extracted_text="第二版计划。"))
                self.assertEqual(reopened.publish_revision(MANAGER, document_id), "v1.1")
                self.assertFalse(reopened.model_use_allowed(MANAGER, document_id, "v1.1"))
                self.assertTrue(reopened.approve_model_use(MANAGER, document_id, "v1.1"))
                self.assertTrue(reopened.model_use_allowed(MANAGER, document_id, "v1.1"))
            finally:
                reopened.close()

    def test_revocation_after_intent_blocks_file_answer_model_call(self):
        manager = self.headers("manager")
        self.assertEqual(self.client.post("/api/v1/documents/5/model-use/approve",
                                          headers=manager, json={"version": "v1.4"}).status_code, 204)
        self.model.after_intent = lambda: self.repo.revoke_model_use(MANAGER, "5", "v1.4")
        response = self.client.post("/api/v1/conversations/answers/stream", headers=manager,
                                    json={"question": "请根据这份文件回答发布前检查项",
                                          "mode": "extract", "source_document_id": "5"})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "SOURCE_UNAVAILABLE")
        self.assertIn("file_intent", self.model.calls)
        self.assertNotIn("file_answer", self.model.calls)

    def test_multi_file_revocation_blocks_all_model_answers(self):
        manager = self.headers("manager")
        document_ids = []
        for title in ("机密项目计划甲", "机密项目计划乙"):
            document_id = self.repo.create_upload(
                MANAGER, title=title, filename="plan.txt", file_type="TXT",
                area="项目空间", visibility=Visibility.ALLOWLIST,
                content=f"{title}：本周完成评审。".encode(),
                extracted_text=f"{title}：本周完成评审。")
            self.assertTrue(self.repo.publish(MANAGER, document_id))
            self.assertTrue(self.repo.approve_model_use(MANAGER, document_id, "v1.0"))
            document_ids.append(document_id)
        self.model.after_intent = lambda: self.repo.revoke_model_use(
            MANAGER, document_ids[1], "v1.0")
        response = self.client.post("/api/v1/conversations/answers/stream", headers=manager,
                                    json={"question": "比较这两个文件的项目计划",
                                          "mode": "extract", "selected_document_ids": document_ids})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "SOURCE_UNAVAILABLE")
        self.assertNotIn("file_answer", self.model.calls)

    def test_local_extract_remains_available_without_model_approval(self):
        manager = self.headers("manager")
        self.client.app.state.collaboration_enabled = False
        response = self.client.post("/api/v1/conversations/answers/stream", headers=manager,
                                    json={"question": "请根据这份文件回答发布前检查项",
                                          "mode": "extract", "source_document_id": "5"})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ")]
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(self.model.calls, [])

    def test_revocation_between_collaboration_nodes_blocks_next_model_call(self):
        manager = self.headers("manager")
        self.assertTrue(self.repo.approve_model_use(MANAGER, "5", "v1.4"))
        created = self.client.post("/api/v1/artifacts", headers=manager, json={
            "kind": "docx", "title": "项目整理", "goal": "整理发布检查项",
            "source_ids": ["5"], "outline": ["发布检查"]})
        self.assertEqual(created.status_code, 201)
        item = created.json()
        self.model.after_supervisor = lambda: self.repo.revoke_model_use(
            MANAGER, "5", "v1.4")
        response = self.client.post(f"/api/v1/artifacts/{item['id']}/collaborate",
                                    headers=manager, json={
                                        "draft_token": item["draft_token"],
                                        "request_id": "approval-revoked-between-nodes"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "SOURCE_UNAVAILABLE")
        self.assertEqual(self.model.calls, ["supervisor"])

    def test_react_rechecks_observations_before_model_receives_them(self):
        self.assertTrue(self.repo.approve_model_use(MANAGER, "5", "v1.4"))
        from app.agent import react

        original = react._search_observation
        def revoke_after_search(*args, **kwargs):
            observation = original(*args, **kwargs)
            self.assertTrue(observation["evidence"])
            self.repo.revoke_model_use(MANAGER, "5", "v1.4")
            return observation

        class NoCallModel:
            def decide(self, question, observations):
                raise AssertionError("revoked evidence reached model")

        with patch.object(react, "_search_observation", side_effect=revoke_after_search):
            result = run_react("发布前检查项是什么？", MANAGER, self.repo, NoCallModel(),
                               initial_search_query="发布前检查项",
                               tool_scope=ReactToolScope(document_ids=frozenset({"5"})))
        self.assertEqual(result["error_code"], "SOURCE_UNAVAILABLE")
        self.assertEqual(result["model_calls"], 0)

    def test_reflection_rechecks_before_reviser(self):
        item = {"kind": "docx", "goal": "整理发布检查", "section_drafts": [{
            "heading": "发布检查", "text": "发布前需检查测试和审批。",
            "citation": {"document_id": "5", "version": "v1.4"},
            "ai_text": "需要检查。", "ai_quote": "发布前需检查测试和审批。"}]}
        calls = []
        class CriticModel:
            def complete(self, stage, payload):
                calls.append(stage)
                return {"issues": [{"section_index": 0, "issue_type": "unclear_wording",
                                    "severity": "minor", "reason": "缺少细节",
                                    "evidence_quote": "发布前需检查测试和审批"}]}

        checks = iter((True, False))
        with self.assertRaisesRegex(ReflectionInvalid, "SOURCE_UNAVAILABLE"):
            run_reflection(item, CriticModel(), source_guard=lambda: next(checks))
        self.assertEqual(calls, ["critic"])

    def test_composition_rechecks_candidates_before_planner_model(self):
        self.assertTrue(self.repo.approve_model_use(MANAGER, "5", "v1.4"))
        from app.api import compound_tasks

        original = compound_tasks.authorized_candidates
        def revoke_after_candidates(*args, **kwargs):
            candidates = original(*args, **kwargs)
            self.assertTrue(candidates)
            self.repo.revoke_model_use(MANAGER, "5", "v1.4")
            return candidates

        class NoCallModel:
            def complete(self, stage, payload):
                raise AssertionError("revoked candidates reached model")

        with patch.object(compound_tasks, "authorized_candidates",
                          side_effect=revoke_after_candidates):
            with self.assertRaisesRegex(CollaborationInvalid, "SOURCE_UNAVAILABLE"):
                _plan("发布前检查项", MANAGER, self.repo, NoCallModel(),
                      source_hints=[{"document_id": "5", "version": "v1.4",
                                     "location": self.repo.get_visible(MANAGER, "5").location
                                     + " · 片段 1"}])


if __name__ == "__main__":
    unittest.main()
