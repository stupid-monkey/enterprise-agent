"""The complex-task comparison shares one plan and preserves both path results."""

import json
import unittest

from app.api.artifacts import ArtifactRepository
from app.api.collaboration import CollaborationInvalid
from app.api.collaboration_runs import CollaborationRunRepository
from eval.evaluate_planned_react import (CASES, FIXED_REPAIR_CASES, QUALITY_HOLDOUT_CASES,
                                         EXPANDED_BUDGET, VARIANTS,
                                         REPAIR_HOLDOUT_CASES, ResearchBudget, evaluate_suite)
from eval.evaluate_research_ablation import _prepare_case
from eval.evaluate_authorized_search import SUBJECTS


class PlannedReactEvaluationTests(unittest.TestCase):
    def test_fixed_knowledge_can_select_deep_rule_from_every_source(self):
        case = json.loads(REPAIR_HOLDOUT_CASES.read_text(encoding="utf-8"))[1]
        subject = SUBJECTS[case["role"]]
        documents, source_ids, key_by_id, _ = _prepare_case(case, subject)
        artifacts = ArtifactRepository(":memory:")
        runs = CollaborationRunRepository(":memory:")
        expected = {(fact["section_index"], fact["source_key"]): fact["phrase"]
                    for fact in case["required_facts"]}

        class SelectingModel:
            def __init__(inner):
                inner.calls = []

            def complete(inner, stage, payload):
                inner.calls.append(stage)
                if stage == "knowledge":
                    indices = []
                    for section, candidates in enumerate(payload["candidate_spans"]):
                        section_indices = []
                        for source_id, spans in zip(source_ids, candidates):
                            phrase = expected[(section, key_by_id[source_id])]
                            section_indices.append(next(
                                index for index, text in enumerate(spans) if phrase in text))
                        indices.append(section_indices)
                    return {"source_quote_indices": indices}
                if stage == "document":
                    return {"drafts": ["；".join(entry["quote"] for entry in section)
                                       for section in payload["evidence_sections"]]}
                raise AssertionError(stage)

        try:
            item = artifacts.create(
                subject, documents, kind="docx", title=case["name"], goal=case["question"],
                source_ids=source_ids, outline=case["outline"],
                composition_plan={"focus": case["outline"], "candidate_count": 2,
                                  "elapsed_ms": 0})
            self.assertEqual(len(item["section_drafts"][1]["supporting_sources"]), 1)
            model = SelectingModel()
            result = runs.execute(subject, item["id"], artifacts, documents, model,
                                  item["draft_token"], "fixed-deep-rules")
            self.assertEqual(model.calls, ["knowledge", "document"])
            for section_index, draft in enumerate(result["section_drafts"]):
                self.assertEqual({entry["citation"]["document_id"]
                                  for entry in draft["ai_evidence"]}, set(source_ids))
                for entry in draft["ai_evidence"]:
                    self.assertIn(expected[(section_index, key_by_id[
                        entry["citation"]["document_id"]])], entry["quote"])
        finally:
            runs.close()
            artifacts._db.close()
            documents.close()

    def test_fixed_writer_rechecks_access_after_knowledge(self):
        case = json.loads(REPAIR_HOLDOUT_CASES.read_text(encoding="utf-8"))[0]
        subject = SUBJECTS[case["role"]]
        documents, source_ids, _, _ = _prepare_case(case, subject)
        artifacts = ArtifactRepository(":memory:")
        runs = CollaborationRunRepository(":memory:")

        class RevokingModel:
            calls = []

            def complete(inner, stage, payload):
                inner.calls.append(stage)
                if stage == "knowledge":
                    indices = [[0 for _ in sources]
                               for sources in payload["candidate_spans"]]
                    documents.set_denied(subject.org_id, source_ids[0], subject.user_id, True)
                    return {"source_quote_indices": indices}
                raise AssertionError("Writer received revoked evidence")

        try:
            item = artifacts.create(
                subject, documents, kind="docx", title=case["name"], goal=case["question"],
                source_ids=source_ids, outline=case["outline"],
                composition_plan={"focus": case["outline"], "candidate_count": 2,
                                  "elapsed_ms": 0})
            model = RevokingModel()
            with self.assertRaisesRegex(CollaborationInvalid, "SOURCE_UNAVAILABLE"):
                runs.execute(subject, item["id"], artifacts, documents, model,
                             item["draft_token"], "fixed-revoked")
            self.assertEqual(model.calls, ["knowledge"])
        finally:
            runs.close()
            artifacts._db.close()
            documents.close()

    def test_offline_paths_use_one_plan_and_produce_cited_documents(self):
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        report = evaluate_suite(cases)
        self.assertEqual(len(report["reports"]), len(cases))
        for case in report["reports"]:
            self.assertEqual(case["planner_calls"], 1)
            self.assertEqual({row["variant"] for row in case["results"]}, set(VARIANTS))
            for row in case["results"]:
                self.assertEqual(row["status"], "completed")
                self.assertTrue(row["citation_supported"])
                self.assertTrue(row["docx_valid"])
                self.assertEqual(len(row["drafts"]), len(case["outline"]))

    def test_expanded_budget_is_explicit_and_reported(self):
        case = json.loads(CASES.read_text(encoding="utf-8"))[0]
        report = evaluate_suite([case], budget=EXPANDED_BUDGET)
        self.assertEqual(report["research_budget"], EXPANDED_BUDGET.__dict__)
        self.assertEqual(report["reports"][0]["research_budget"], EXPANDED_BUDGET.__dict__)
        self.assertEqual(ResearchBudget().max_tool_calls, 2)
        self.assertEqual(ResearchBudget().max_reported_tokens, 20000)
        self.assertEqual(EXPANDED_BUDGET.max_tool_calls, 3)
        self.assertEqual(EXPANDED_BUDGET.max_reported_tokens, 40000)

    def test_quality_holdout_has_new_cases_and_section_bound_facts(self):
        previous = {case["name"] for case in json.loads(CASES.read_text(encoding="utf-8"))}
        holdout = json.loads(QUALITY_HOLDOUT_CASES.read_text(encoding="utf-8"))
        self.assertEqual(len(holdout), 4)
        self.assertFalse(previous.intersection(case["name"] for case in holdout))
        for case in holdout:
            self.assertEqual(len(case["outline"]), 2)
            self.assertEqual(len(case["documents"]), 2)
            self.assertEqual(len(case["required_facts"]), 4)
            self.assertEqual({(fact["section_index"], fact["source_key"])
                              for fact in case["required_facts"]},
                             {(section, source) for section in (0, 1)
                              for source in case["source_keys"]})

    def test_fixed_repair_holdout_is_distinct_and_section_bound(self):
        prior = {case["name"] for dataset in (CASES, QUALITY_HOLDOUT_CASES,
                                               REPAIR_HOLDOUT_CASES)
                 for case in json.loads(dataset.read_text(encoding="utf-8"))}
        cases = json.loads(FIXED_REPAIR_CASES.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 3)
        self.assertFalse(prior.intersection(case["name"] for case in cases))
        for case in cases:
            self.assertEqual({(fact["section_index"], fact["source_key"])
                              for fact in case["required_facts"]},
                             {(section, source) for section in (0, 1)
                              for source in case["source_keys"]})


if __name__ == "__main__":
    unittest.main()
