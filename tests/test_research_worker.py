"""An evidence worker is delegated only for bounded multi-source composition."""

import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent.react import ReactToolScope, _search_observation
from app.agent.research_worker import ResearchTask, run_research_task
from app.api.artifacts import ArtifactRepository, SourceVersionChanged
from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.collaboration import CollaborationInvalid
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.compound_tasks import authorized_candidates
from app.api.documents import DocumentRepository
from app.api.main import create_app
from app.security.policy import Classification, ResourceAction, Subject, UserRole, Visibility
from eval.evaluate_research_ablation import (SUITE_CASES, VALIDATION_CASES, EXPANDED_CASES,
                                             LONG_CASES,
                                             _fact_checks, _prepare_case,
                                             evaluate_case, evaluate_suite)
from eval.evaluate_planned_react import REPAIR_HOLDOUT_CASES


MANAGER = Subject("manager-001", "demo-org", frozenset({"product"}),
                  Classification.DEPARTMENT, role=UserRole.DEPARTMENT_MANAGER)


class ResearchModel:
    def __init__(self, *, fail_first=False, revoke=None):
        self.calls = 0
        self.observations = []
        self.fail_first = fail_first
        self.revoke = revoke

    def decide(self, question, observations):
        self.calls += 1
        self.observations.append(observations)
        if self.fail_first:
            self.fail_first = False
            raise TimeoutError("synthetic research timeout")
        if not observations:
            return {"action": "search", "query": "知识检索权限治理和文档生成"}
        if self.revoke:
            self.revoke()
        evidence = observations[-1]["evidence"]
        if not evidence:
            return {"action": "finish", "quotes": []}
        return {"action": "finish", "quotes": [
            {"observation_id": "o1", "evidence_index": index,
             "quote": source["text"][:80]}
            for index, source in enumerate(evidence)]}


class CompositionModel:
    def __init__(self):
        self.calls = []

    def complete(self, stage, payload):
        self.calls.append(stage)
        if stage == "compose_supervisor":
            return {"title": "项目资料汇报", "source_ids": [
                source["document_id"] for source in payload["candidates"][:2]],
                "headings": ["知识检索权限治理和文档生成"],
                "focus": ["知识检索权限治理和文档生成"]}
        if stage == "supervisor":
            return {"focus": payload["headings"]}
        if stage == "knowledge":
            return {"source_quotes": [[source["text"][:80] for source in section]
                                      for section in payload["evidence_sections"]]}
        if stage == "document":
            return {"drafts": ["根据资料：" + quote for quote in payload["quotes"]]}
        raise AssertionError(f"Unexpected model stage: {stage}")


class ResearchWorkerTests(unittest.TestCase):
    def setUp(self):
        self.documents = DocumentRepository(":memory:", seed_demo=True)
        self.artifacts = ArtifactRepository(":memory:")

    def tearDown(self):
        self.documents.close()
        self.artifacts._db.close()

    def _planned_artifact(self):
        sources = ["3", "4"]
        versions = {source_id: self.documents.text_for(
            MANAGER, source_id, ResourceAction.USE_FOR_GENERATION)[0].version
            for source_id in sources}
        return self.artifacts.create_planned_from_question(
            MANAGER, self.documents, question="知识检索权限治理和文档生成",
            request_id="fault-injection", title="项目资料汇报", source_ids=sources,
            outline=["知识检索权限治理和文档生成"],
            plan={"focus": ["知识检索权限治理和文档生成"],
                  "candidate_count": 2, "elapsed_ms": 0},
            source_versions=versions)

    def test_scoped_search_ranks_inside_selected_source(self):
        question = "知识检索权限治理和文档生成"
        self.assertEqual(
            [hit.document.document_id for hit in self.documents.search_visible(
                MANAGER, question, limit=1)], ["3"])
        self.assertEqual(
            [hit.document.document_id for hit in self.documents.search_visible(
                MANAGER, question, limit=1, document_ids=frozenset({"4"}))], ["4"])

    def test_contract_and_evidence_are_bound_to_selected_sources(self):
        model = ResearchModel()
        result = run_research_task(ResearchTask(
            "task-001", "汇总产品项目资料", frozenset({"3", "4"})),
            MANAGER, self.documents, model)
        self.assertEqual(result["status"], "evidence_ready")
        self.assertEqual((result["model_calls"], result["tool_calls"]), (1, 1))
        self.assertEqual({entry["citation"]["document_id"] for entry in result["evidence"]},
                         {"3", "4"})
        self.assertEqual({entry["document_id"] for entry in model.observations[0][0]["evidence"]},
                         {"3", "4"})
        with self.assertRaisesRegex(ValueError, "INVALID_RESEARCH_SOURCES"):
            ResearchTask("task-002", "非法来源", frozenset({"3"}))

    def test_worker_returns_one_verified_quote_per_short_source(self):
        ids = []
        for suffix in ("甲", "乙"):
            text = (f"海棠项目{suffix}基础说明。"
                    f"海棠项目{suffix}验收必须进行恢复演练。")
            document_id = self.documents.create_upload(
                MANAGER, title=f"海棠项目{suffix}规范", filename=f"{suffix}.md",
                file_type="MD", area="项目空间", visibility=Visibility.DEPARTMENT,
                content=text.encode("utf-8"), extracted_text=text)
            self.documents.publish(MANAGER, document_id)
            ids.append(document_id)

        class SelectQuotes:
            def __init__(inner):
                inner.calls = 0

            def decide(inner, question, observations):
                inner.calls += 1
                return {"action": "finish", "quotes": [
                    {"observation_id": "o1", "evidence_index": index,
                     "quote": source["text"]}
                    for index, source in enumerate(observations[-1]["evidence"])]}

        model = SelectQuotes()
        result = run_research_task(ResearchTask(
            "search-again", "海棠项目基础说明", frozenset(ids)),
            MANAGER, self.documents, model)
        self.assertEqual(result["status"], "evidence_ready")
        self.assertEqual((result["model_calls"], result["tool_calls"]), (1, 1))
        self.assertEqual({entry["citation"]["document_id"] for entry in result["evidence"]},
                         set(ids))
        self.assertTrue(all("恢复演练" in entry["quote"] for entry in result["evidence"]))

    def test_direct_one_section_docx_uses_worker_without_compound_plan(self):
        item = self.artifacts.create(
            MANAGER, self.documents, kind="docx", title="项目资料汇报",
            goal="知识检索权限治理和文档生成", source_ids=["3", "4"],
            outline=["知识检索权限治理和文档生成"])
        runs = CollaborationRunRepository(":memory:")
        try:
            result = runs.execute(
                MANAGER, item["id"], self.artifacts, self.documents,
                CompositionModel(), item["draft_token"], "direct-worker",
                enable_agentic_research=True, research_model=ResearchModel())
            self.assertEqual([step["agent"] for step in result["collaboration_trace"]],
                             ["supervisor", "research", "knowledge", "document", "validator"])
            self.assertTrue(runs.get_latest(
                MANAGER, item["id"], self.artifacts, self.documents)["research_mode"])
        finally:
            runs.close()

    def test_default_api_capability_and_explicit_disable(self):
        auth = LocalAuth([LocalAccount("manager", hash_password("password"), MANAGER)])
        for configured, expected in ((None, True), ("false", False)):
            with self.subTest(configured=configured), patch.dict(os.environ, {
                    "MEMORY_BACKEND": "sqlite", "CONVERSATION_BACKEND": "sqlite"}):
                if configured is None:
                    os.environ.pop("ENABLE_AGENTIC_RESEARCH", None)
                else:
                    os.environ["ENABLE_AGENTIC_RESEARCH"] = configured
                client = TestClient(create_app(
                    auth, self.documents, artifacts=self.artifacts,
                    collaboration_model=CompositionModel(), react_model=ResearchModel()))
                try:
                    self.assertEqual(client.app.state.agentic_research_enabled, expected)
                finally:
                    if client.app.state.collaboration_runs is not None:
                        client.app.state.collaboration_runs.close()

    def test_multi_segment_docx_uses_worker_by_default(self):
        text = "海棠项目背景说明。\n\n海棠项目验收须进行恢复演练。"
        long_id = self.documents.create_upload(
            MANAGER, title="海棠项目验收规范", filename="handover.md",
            file_type="MD", area="项目空间", visibility=Visibility.DEPARTMENT,
            content=text.encode("utf-8"), extracted_text=text)
        self.documents.publish(MANAGER, long_id)
        short_text = "海棠项目验收记录须由部门负责人确认。"
        short_id = self.documents.create_upload(
            MANAGER, title="海棠项目验收记录", filename="record.md",
            file_type="MD", area="项目空间", visibility=Visibility.DEPARTMENT,
            content=short_text.encode("utf-8"), extracted_text=short_text)
        self.documents.publish(MANAGER, short_id)
        item = self.artifacts.create(
            MANAGER, self.documents, kind="docx", title="验收要求",
            goal="整理海棠项目验收要求", source_ids=[long_id, short_id],
            outline=["验收要求"])

        class PickOnePerSource:
            def decide(inner, question, observations):
                quotes = []
                selected = set()
                for observation in observations:
                    for index, source in enumerate(observation["evidence"]):
                        if source["document_id"] in selected:
                            continue
                        selected.add(source["document_id"])
                        quotes.append({"observation_id": observation["id"],
                                       "evidence_index": index,
                                       "quote": source["text"][:80]})
                return {"action": "finish", "quotes": quotes}

        runs = CollaborationRunRepository(":memory:")
        try:
            result = runs.execute(
                MANAGER, item["id"], self.artifacts, self.documents,
                CompositionModel(), item["draft_token"], "long-source",
                enable_agentic_research=True, research_model=PickOnePerSource())
            self.assertTrue(runs.get_latest(
                MANAGER, item["id"], self.artifacts, self.documents)["research_mode"])
            self.assertTrue(any(step["agent"] == "research"
                                for step in result["collaboration_trace"]))
        finally:
            runs.close()

    def test_scoped_followup_search_can_select_unseen_segment(self):
        text = "海棠项目背景说明。\n\n海棠项目验收须进行恢复演练。"
        document_id = self.documents.create_upload(
            MANAGER, title="海棠项目验收规范", filename="segments.md",
            file_type="MD", area="项目空间", visibility=Visibility.DEPARTMENT,
            content=text.encode("utf-8"), extracted_text=text)
        self.documents.publish(MANAGER, document_id)
        scope = ReactToolScope(allowed_tools=frozenset({"search"}),
                               document_ids=frozenset({document_id}))
        first = _search_observation("海棠项目验收", "o1", MANAGER,
                                    self.documents, None, scope)
        self.assertEqual(len(first["evidence"]), 1)
        seen = {(document_id, first["evidence"][0]["location"])}
        second = _search_observation("海棠项目验收", "o2", MANAGER,
                                     self.documents, None, scope, seen_locations=seen)
        self.assertEqual(len(second["evidence"]), 1)
        self.assertNotEqual(first["evidence"][0]["location"],
                            second["evidence"][0]["location"])

    def test_long_source_prefetch_exposes_later_rules_with_valid_citations(self):
        for case in json.loads(LONG_CASES.read_text(encoding="utf-8")):
            with self.subTest(case=case["name"]):
                documents, ids, key_by_id, facts = _prepare_case(case, MANAGER)
                expected = {key: fact["phrase"] for fact in facts
                            for key in [fact["source_key"]]}

                class ChooseMarkedFacts:
                    def decide(inner, question, observations):
                        quotes = []
                        for document_id in ids:
                            match = next((
                                (observation, index, source)
                                for observation in observations
                                for index, source in enumerate(observation["evidence"])
                                if source["document_id"] == document_id
                                and expected[key_by_id[document_id]] in source["text"]), None)
                            if match is not None:
                                observation, index, source = match
                                quotes.append({"observation_id": observation["id"],
                                               "evidence_index": index,
                                               "quote": source["text"][:400]})
                        return {"action": "finish", "quotes": quotes}

                try:
                    result = run_research_task(ResearchTask(
                        "long-prefetch", case["question"], frozenset(ids)),
                        MANAGER, documents, ChooseMarkedFacts())
                    self.assertEqual(result["status"], "evidence_ready")
                    self.assertEqual((result["model_calls"], result["tool_calls"]), (1, 1))
                    self.assertEqual({entry["citation"]["document_id"]
                                      for entry in result["evidence"]}, set(ids))
                finally:
                    documents.close()

    def test_scoped_worker_recovers_from_empty_search_and_keeps_deep_evidence(self):
        case = json.loads(REPAIR_HOLDOUT_CASES.read_text(encoding="utf-8"))[0]
        documents, ids, key_by_id, _ = _prepare_case(case, MANAGER)
        expected = {fact["source_key"]: fact["phrase"] for fact in case["required_facts"]
                    if fact["section_index"] == 0}

        class SearchingModel:
            def __init__(inner):
                inner.calls = 0

            def decide(inner, question, observations):
                inner.calls += 1
                if not any(item.get("finish_only") for item in observations):
                    return {"action": "search", "query": f"无关检索词{inner.calls}"}
                quotes = []
                for document_id in ids:
                    match = next((
                        (observation, index, entry)
                        for observation in observations for index, entry in
                        enumerate(observation.get("evidence", []))
                        if entry["document_id"] == document_id
                        and expected[key_by_id[document_id]] in entry["text"]), None)
                    if match:
                        observation, index, entry = match
                        quotes.append({"observation_id": observation["id"],
                                       "evidence_index": index,
                                       "quote": entry["text"][:400]})
                return {"action": "finish", "quotes": quotes}

        try:
            model = SearchingModel()
            result = run_research_task(ResearchTask(
                "recover-empty-search", case["outline"][0], frozenset(ids),
                max_model_calls=4, max_tool_calls=3), MANAGER, documents, model)
            self.assertEqual(result["status"], "evidence_ready")
            self.assertEqual(model.calls, 3)
            self.assertEqual({entry["citation"]["document_id"]
                              for entry in result["evidence"]}, set(ids))
            self.assertTrue(any(step.get("reason") == "NO_PROGRESS"
                                for step in result["trace"]))
            self.assertEqual(result["trace"][0]["source_counts"],
                             {document_id: 5 for document_id in ids})
        finally:
            documents.close()

    def test_scoped_worker_repeated_query_uses_existing_authorized_quotes(self):
        case = json.loads(REPAIR_HOLDOUT_CASES.read_text(encoding="utf-8"))[1]
        documents, ids, key_by_id, _ = _prepare_case(case, MANAGER)
        expected = {fact["source_key"]: fact["phrase"] for fact in case["required_facts"]
                    if fact["section_index"] == 0}

        class RepeatingModel:
            def decide(inner, question, observations):
                if not any(item.get("finish_only") for item in observations):
                    return {"action": "search", "query": "无关词汇无关词汇"}
                quotes = []
                for document_id in ids:
                    observation, index, entry = next(
                        (observation, index, entry)
                        for observation in observations for index, entry in
                        enumerate(observation.get("evidence", []))
                        if entry["document_id"] == document_id
                        and expected[key_by_id[document_id]] in entry["text"])
                    quotes.append({"observation_id": observation["id"],
                                   "evidence_index": index, "quote": entry["text"][:400]})
                return {"action": "finish", "quotes": quotes}

        try:
            result = run_research_task(ResearchTask(
                "recover-repeat", case["outline"][0], frozenset(ids),
                max_model_calls=4, max_tool_calls=3), MANAGER, documents, RepeatingModel())
            self.assertEqual(result["status"], "evidence_ready")
            self.assertEqual(result["model_calls"], 3)
            self.assertTrue(any(step.get("reason") == "REPEATED_ACTION"
                                for step in result["trace"]))
        finally:
            documents.close()

    def test_revocation_during_tool_loop_fails_closed(self):
        model = ResearchModel(revoke=lambda: self.documents.set_denied(
            "demo-org", "3", MANAGER.user_id, True))
        result = run_research_task(ResearchTask(
            "task-003", "汇总产品项目资料", frozenset({"3", "4"})),
            MANAGER, self.documents, model)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_code"], "SOURCE_UNAVAILABLE")
        self.assertEqual(result["evidence"], [])

    def test_partial_source_coverage_is_not_a_valid_delivery(self):
        class OneSourceModel(ResearchModel):
            def decide(self, question, observations):
                action = super().decide(question, observations)
                if action["action"] == "finish":
                    action["quotes"] = action["quotes"][:1]
                return action

        result = run_research_task(ResearchTask(
            "task-004", "汇总产品项目资料", frozenset({"3", "4"})),
            MANAGER, self.documents, OneSourceModel())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_code"], "INCOMPLETE_SOURCE_COVERAGE")
        self.assertEqual(result["evidence"], [])

    def test_duplicate_quote_for_one_source_is_not_a_valid_delivery(self):
        class DuplicateSourceModel(ResearchModel):
            def decide(self, question, observations):
                action = super().decide(question, observations)
                if action["action"] == "finish":
                    action["quotes"].append(action["quotes"][0].copy())
                return action

        result = run_research_task(ResearchTask(
            "task-duplicate", "汇总产品项目资料", frozenset({"3", "4"})),
            MANAGER, self.documents, DuplicateSourceModel())
        self.assertEqual((result["status"], result["error_code"]),
                         ("failed", "INCOMPLETE_SOURCE_COVERAGE"))
        self.assertEqual(result["evidence"], [])

    def test_revocation_after_research_blocks_writer_and_recovery_rechecks(self):
        item = self._planned_artifact()
        model = CompositionModel()
        research = ResearchModel()
        runs = CollaborationRunRepository(":memory:")
        original = run_research_task

        def revoke_after_research(*args):
            result = original(*args)
            self.documents.set_denied("demo-org", "3", MANAGER.user_id, True)
            return result

        try:
            with patch("app.api.collaboration.run_research_task", side_effect=revoke_after_research):
                with self.assertRaisesRegex(CollaborationInvalid, "RESEARCH_SOURCE_UNAVAILABLE"):
                    runs.execute(MANAGER, item["id"], self.artifacts, self.documents, model,
                                 item["draft_token"], "fault-injection",
                                 enable_agentic_research=True, research_model=research)
            self.assertEqual(model.calls, [])
            self.assertIsNone(runs.get_latest(MANAGER, item["id"], self.artifacts, self.documents))
            self.documents.set_denied("demo-org", "3", MANAGER.user_id, False)
            failed = runs.get_latest(MANAGER, item["id"], self.artifacts, self.documents)
            self.assertEqual((failed["status"], failed["stage"]),
                             ("failed", "document"))
            self.assertEqual(failed["error_code"], "RESEARCH_SOURCE_UNAVAILABLE")
            self.assertNotIn("ai_text", self.artifacts.get(
                MANAGER, item["id"], self.documents)["section_drafts"][0])
            recovered = runs.execute(
                MANAGER, item["id"], self.artifacts, self.documents, model,
                item["draft_token"], "fault-injection",
                enable_agentic_research=False, research_model=research)
            self.assertEqual(model.calls, ["document"])
            self.assertEqual(research.calls, 1)
            self.assertTrue(recovered["section_drafts"][0]["ai_evidence"])
        finally:
            runs.close()

    def test_version_change_after_research_blocks_writer_and_old_checkpoint(self):
        item = self._planned_artifact()
        model = CompositionModel()
        runs = CollaborationRunRepository(":memory:")
        original = run_research_task

        def change_version_after_research(*args):
            result = original(*args)
            with self.documents._db:
                self.documents._db.execute(
                    "UPDATE documents SET version = 'v9.0' WHERE document_id = '3'")
            return result

        try:
            with patch("app.api.collaboration.run_research_task",
                       side_effect=change_version_after_research):
                with self.assertRaisesRegex(CollaborationInvalid, "RESEARCH_SOURCE_UNAVAILABLE"):
                    runs.execute(MANAGER, item["id"], self.artifacts, self.documents, model,
                                 item["draft_token"], "fault-injection",
                                 enable_agentic_research=True, research_model=ResearchModel())
            self.assertEqual(model.calls, [])
            self.assertIsNone(runs.get_latest(MANAGER, item["id"], self.artifacts, self.documents))
            with self.assertRaises(SourceVersionChanged):
                runs.execute(MANAGER, item["id"], self.artifacts, self.documents, model,
                             item["draft_token"], "fault-injection",
                             enable_agentic_research=True, research_model=ResearchModel())
            self.assertEqual(model.calls, [])
        finally:
            runs.close()

    def test_revocation_during_writer_discards_result_before_checkpoint(self):
        item = self._planned_artifact()
        class RevokingWriter(CompositionModel):
            def complete(inner, stage, payload):
                if stage == "document":
                    self.documents.set_denied("demo-org", "4", MANAGER.user_id, True)
                return super().complete(stage, payload)

        model = RevokingWriter()
        runs = CollaborationRunRepository(":memory:")
        try:
            with self.assertRaisesRegex(CollaborationInvalid, "RESEARCH_SOURCE_UNAVAILABLE"):
                runs.execute(MANAGER, item["id"], self.artifacts, self.documents, model,
                             item["draft_token"], "fault-injection",
                             enable_agentic_research=True, research_model=ResearchModel())
            self.documents.set_denied("demo-org", "4", MANAGER.user_id, False)
            failed = runs.get_latest(MANAGER, item["id"], self.artifacts, self.documents)
            self.assertEqual(failed["stage"], "document")
            self.assertEqual([step["agent"] for step in failed["trace"]],
                             ["supervisor", "research", "knowledge"])
            self.assertNotIn("ai_text", self.artifacts.get(
                MANAGER, item["id"], self.documents)["section_drafts"][0])
        finally:
            runs.close()

    def test_writer_timeout_resumes_from_research_checkpoint_after_reopen(self):
        item = self._planned_artifact()
        research = ResearchModel()

        class TimeoutOnceWriter(CompositionModel):
            def __init__(inner):
                super().__init__()
                inner.fail_once = True

            def complete(inner, stage, payload):
                if stage == "document" and inner.fail_once:
                    inner.fail_once = False
                    inner.calls.append(stage)
                    raise TimeoutError("synthetic writer timeout")
                return super().complete(stage, payload)

        model = TimeoutOnceWriter()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "writer_timeout.sqlite3"
            runs = CollaborationRunRepository(path)
            try:
                with self.assertRaises(TimeoutError):
                    runs.execute(MANAGER, item["id"], self.artifacts, self.documents, model,
                                 item["draft_token"], "fault-injection",
                                 enable_agentic_research=True, research_model=research)
                failed = runs.get_latest(MANAGER, item["id"], self.artifacts, self.documents)
                self.assertEqual((failed["stage"], failed["error_code"]),
                                 ("document", "TimeoutError"))
                self.assertEqual([step["agent"] for step in failed["trace"]],
                                 ["supervisor", "research", "knowledge"])
                self.assertEqual(research.calls, 1)
            finally:
                runs.close()
            runs = CollaborationRunRepository(path)
            try:
                recovered = runs.execute(
                    MANAGER, item["id"], self.artifacts, self.documents, model,
                    item["draft_token"], "fault-injection",
                    enable_agentic_research=False, research_model=research)
                self.assertEqual(runs.get_latest(
                    MANAGER, item["id"], self.artifacts, self.documents)["attempts"], 2)
                self.assertEqual(research.calls, 1)
                self.assertEqual(model.calls, ["document", "document"])
                self.assertEqual(recovered["status"], "pending")
                self.assertTrue(recovered["section_drafts"][0]["ai_evidence"])
            finally:
                runs.close()

    def test_compound_coordinator_delegates_and_recovers_research_node(self):
        model = CompositionModel()
        research = ResearchModel(fail_first=True)
        auth = LocalAuth([LocalAccount("manager", hash_password("password"), MANAGER)])
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "ENABLE_AGENTIC_RESEARCH": "true", "MEMORY_BACKEND": "sqlite",
                "CONVERSATION_BACKEND": "sqlite"}):
            run_path = Path(directory) / "collaboration.sqlite3"
            runs = CollaborationRunRepository(run_path)
            client = TestClient(create_app(
                auth, self.documents, artifacts=self.artifacts,
                collaboration_model=model, collaboration_runs=runs,
                react_model=research))
            token = client.post("/api/v1/auth/login", json={
                "username": "manager", "password": "password"}).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            self.assertTrue(client.get("/api/v1/capabilities", headers=headers).json()[
                "agentic_research"])
            body = {"question": "知识检索权限治理和文档生成", "request_id": "agentic-research-001"}
            first = client.post("/api/v1/artifacts/compose-run", headers=headers, json=body)
            self.assertEqual(first.status_code, 200)
            first_run = first.json()["run"]
            self.assertEqual((first.json()["status"], first_run["stage"]), ("failed", "research"))
            self.assertTrue(first_run["research_mode"])
            self.assertEqual([step["agent"] for step in first_run["trace"]], ["supervisor"])
            self.assertEqual(model.calls, ["compose_supervisor"])

            runs.close()
            client.app.state.collaboration_runs = CollaborationRunRepository(run_path)
            client.app.state.react_model = research
            client.app.state.agentic_research_enabled = False  # Saved run mode must survive config changes.
            item = first.json()["artifact"]
            resumed = client.post(f"/api/v1/artifacts/{item['id']}/collaborate",
                                  headers=headers, json={"draft_token": item["draft_token"],
                                                         "request_id": body["request_id"]})
            self.assertEqual(resumed.status_code, 200)
            artifact = resumed.json()
            self.assertEqual([step["agent"] for step in artifact["collaboration_trace"]],
                             ["supervisor", "research", "knowledge", "document", "validator"])
            self.assertEqual(model.calls, ["compose_supervisor", "document"])
            self.assertIn("ai_evidence", artifact["section_drafts"][0])
            self.assertTrue(artifact["section_drafts"][0]["ai_quote"])
            self.assertEqual(research.calls, 2)
            client.app.state.collaboration_runs.close()

    def test_ablation_holds_plan_constant_and_reports_actual_worker_use(self):
        report = evaluate_case({
            "name": "manager_cross_source", "role": "manager",
            "question": "知识检索权限治理和文档生成", "expected_ids": ["3", "4"],
            "expected_fact": "知识检索",
        })
        fixed, agentic = report["results"]
        self.assertEqual((fixed["research_used"], agentic["research_used"]), (False, True))
        self.assertTrue(fixed["passed"] and agentic["passed"])
        self.assertEqual((fixed["model_calls"], agentic["model_calls"]), (2, 2))

    def test_independent_suite_reports_per_source_fact_coverage(self):
        cases = json.loads(SUITE_CASES.read_text(encoding="utf-8"))
        report = evaluate_suite(cases)
        self.assertEqual(report["case_names"], [case["name"] for case in cases])
        self.assertFalse(report["semantic_quality_measured"])
        self.assertEqual(len(report["reports"]), 3)
        for item in report["reports"]:
            self.assertEqual(len(item["results"]), 2)
            self.assertEqual(set(item["source_keys"]),
                             set(next(case["source_keys"] for case in cases
                                      if case["name"] == item["case"])))
            for row in item["results"]:
                self.assertEqual(len(row["fact_checks"]),
                                 len(next(case["required_facts"] for case in cases
                                          if case["name"] == item["case"])))
                self.assertTrue(0 <= row["source_coverage"] <= 1)
        self.assertEqual(report["summary"]["agentic_research"]["passed"], 3)

    def test_suite_rejects_fact_not_present_in_fixture(self):
        case = json.loads(SUITE_CASES.read_text(encoding="utf-8"))[0]
        case["required_facts"][0]["phrase"] = "来源中不存在的数字"
        with self.assertRaisesRegex(ValueError, "INVALID_RESEARCH_SUITE_FACT"):
            evaluate_case(case)

    def test_separate_validation_sources_run_with_same_plan(self):
        cases = json.loads(VALIDATION_CASES.read_text(encoding="utf-8"))
        report = evaluate_suite(cases, dataset_name=VALIDATION_CASES.name)
        self.assertEqual(report["dataset"], VALIDATION_CASES.name)
        self.assertEqual(report["summary"]["fixed"]["passed"], 3)
        self.assertEqual(report["summary"]["agentic_research"]["passed"], 3)
        self.assertEqual({tuple(item["execution_order"]) for item in report["reports"]},
                         {("fixed", "agentic_research"), ("agentic_research", "fixed")})

    def test_expanded_fixture_preflight_without_model_calls(self):
        cases = json.loads(EXPANDED_CASES.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({case["name"] for case in cases}), 12)
        for case in cases:
            with self.subTest(case=case["name"]):
                documents, source_ids, _, facts = _prepare_case(case, MANAGER)
                try:
                    candidates = authorized_candidates(case["question"], MANAGER, documents)
                    self.assertEqual({candidate["document_id"] for candidate in candidates},
                                     set(source_ids))
                    sources = [documents.text_for(
                        MANAGER, source_id, ResourceAction.USE_FOR_GENERATION)
                        for source_id in source_ids]
                    draft = ArtifactRepository._drafts([case["question"]], sources)[0]
                    self.assertEqual(
                        {entry["citation"]["document_id"]
                         for entry in draft["supporting_sources"]},
                        set(source_ids))
                    self.assertEqual({fact["source_key"] for fact in facts},
                                     set(case["source_keys"]))
                finally:
                    documents.close()

    def test_fixed_draft_keeps_all_three_planned_sources(self):
        case = json.loads(SUITE_CASES.read_text(encoding="utf-8"))[2]
        documents, source_ids, _, _ = _prepare_case(case, MANAGER)
        try:
            sources = [documents.text_for(MANAGER, source_id, ResourceAction.USE_FOR_GENERATION)
                       for source_id in source_ids]
            draft = ArtifactRepository._drafts([case["question"]], sources)[0]
            self.assertEqual({entry["citation"]["document_id"]
                              for entry in draft["supporting_sources"]}, set(source_ids))
        finally:
            documents.close()

    def test_evaluation_accepts_labeled_number_rendering_but_requires_original_quote(self):
        facts = [{"source_key": "rule", "phrase": "十五分钟",
                  "accepted_draft_phrases": ["15分钟"]}]
        result = {"section_drafts": [{"ai_text": "须在15分钟内通知负责人",
                                      "ai_evidence": [{"quote": "十五分钟内通知负责人",
                                                       "citation": {"document_id": "source-1"}}]}]}
        checks = _fact_checks(result, facts, {"rule": "source-1"})
        self.assertTrue(checks[0]["draft_present"])
        self.assertEqual(checks[0]["draft_match"], "15分钟")
        self.assertTrue(checks[0]["quote_present"])
        result["section_drafts"][0]["ai_evidence"][0]["quote"] = "只保留不相关句子"
        self.assertFalse(_fact_checks(result, facts, {"rule": "source-1"})[0]["quote_present"])


if __name__ == "__main__":
    unittest.main()
