"""One-plan comparison of fixed evidence selection and per-section ReAct research."""

import argparse
import hashlib
import io
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from docx import Document

from app.agent.react import OpenAIReactModel
from app.agent.research_worker import ResearchTask, research_evidence_current, run_research_task
from app.api.artifacts import ArtifactRepository
from app.api.collaboration import OpenAICollaborationModel
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.documents import DocumentRepository
from app.llm.client import MODEL_NAME
from eval.evaluate_authorized_search import SUBJECTS
from eval.evaluate_composition import (ObservedModel, ObservedResearchModel,
                                       SyntheticModel, _evidence_valid)
from eval.evaluate_research_ablation import _prepare_case


CASES = Path(__file__).with_name("planned_react_complex_cases.json")
QUALITY_HOLDOUT_CASES = Path(__file__).with_name("planned_react_quality_holdout_cases.json")
REPAIR_HOLDOUT_CASES = Path(__file__).with_name("planned_react_repair_holdout_cases.json")
FIXED_REPAIR_CASES = Path(__file__).with_name("planned_react_fixed_repair_cases.json")
VARIANTS = ("fixed", "planned_react")


@dataclass(frozen=True)
class ResearchBudget:
    max_model_calls: int = 3
    max_tool_calls: int = 2
    deadline_seconds: float = 45.0
    max_context_chars: int = 10000
    max_reported_tokens: int = 20000
    model_timeout_seconds: float = 20.0
    max_output_tokens: int = 900


EXPANDED_BUDGET = ResearchBudget(
    max_model_calls=4, max_tool_calls=3, deadline_seconds=90.0,
    max_context_chars=18000, max_reported_tokens=40000,
    model_timeout_seconds=45.0, max_output_tokens=1400)


class SyntheticSectionResearchModel:
    """Exercise source coverage and handoffs; this is not an answer-quality model."""

    def decide(self, question: str, observations: list[dict]) -> dict:
        by_source = {}
        for observation in observations:
            for index, entry in enumerate(observation.get("evidence", [])):
                by_source[entry["document_id"]] = (observation["id"], index, entry["text"])
        required = {item["source_id"] for item in observations if "source_id" in item}
        if len(by_source) < len(required) and not any(
                item.get("query") == question[:2] for item in observations):
            return {"action": "search", "query": question[:2]}
        return {"action": "finish", "quotes": [
            {"observation_id": observation_id, "evidence_index": index,
             "quote": text[:400]}
            for observation_id, index, text in by_source.values()]}


def _plan(case: dict, model: ObservedModel) -> tuple[list[str], dict]:
    headings = case["outline"]
    if not 2 <= len(headings) <= 3 or any(not isinstance(item, str) or not item.strip()
                                          or len(item) > 100 for item in headings):
        raise ValueError("INVALID_COMPLEX_OUTLINE")
    started = time.perf_counter()
    output = model.complete("supervisor", {"goal": case["question"], "headings": headings})
    focus = output.get("focus")
    if (not isinstance(focus, list) or len(focus) != len(headings)
            or any(not isinstance(item, str) or not item.strip() or len(item) > 100
                   for item in focus)):
        raise ValueError("INVALID_COMPLEX_PLAN")
    return focus, {"focus": focus, "candidate_count": len(case["source_keys"]),
                   "elapsed_ms": round((time.perf_counter() - started) * 1000)}


def _create_artifact(case: dict, subject, documents: DocumentRepository,
                     source_ids: list[str], plan: dict) -> tuple[ArtifactRepository, dict]:
    artifacts = ArtifactRepository(":memory:")
    try:
        item = artifacts.create(
            subject, documents, kind="docx", title=case["name"], goal=case["question"],
            source_ids=source_ids, outline=case["outline"], composition_plan=plan)
        if item is None:
            raise ValueError("ARTIFACT_CREATION_FAILED")
        return artifacts, item
    except Exception:
        artifacts._db.close()
        raise


def _fixed(case: dict, subject, documents: DocumentRepository,
           source_ids: list[str], plan: dict, *, live: bool) -> tuple[dict | None, dict]:
    artifacts, item = _create_artifact(case, subject, documents, source_ids, plan)
    runs = CollaborationRunRepository(":memory:")
    model = ObservedModel(OpenAICollaborationModel() if live else SyntheticModel())
    try:
        try:
            result = runs.execute(subject, item["id"], artifacts, documents, model,
                                  item["draft_token"], "complex-fixed",
                                  enable_agentic_research=False)
            error = None
        except Exception as exc:
            result = None
            error = str(exc) if str(exc).isupper() else type(exc).__name__
        run = runs.get_latest(subject, item["id"], artifacts, documents)
        return result, {"error_code": run["error_code"] if run and run["error_code"] else error,
                        "stage": run["stage"] if run else None,
                        "model_calls": len(model.calls), "usage": model.usage_records,
                        "trace": run["trace"] if run else [],
                        "docx_valid": _docx_valid(artifacts, result, subject, documents)}
    finally:
        runs.close()
        artifacts._db.close()


def _planned_react(case: dict, subject, documents: DocumentRepository,
                   source_ids: list[str], plan: dict, *, live: bool,
                   budget: ResearchBudget) -> tuple[dict | None, dict]:
    artifacts, item = _create_artifact(case, subject, documents, source_ids, plan)
    model = ObservedModel(OpenAICollaborationModel() if live else SyntheticModel())
    research = ObservedResearchModel(
        OpenAIReactModel(allowed_tools=frozenset({"search"}),
                         timeout_seconds=budget.model_timeout_seconds,
                         max_output_tokens=budget.max_output_tokens) if live
        else SyntheticSectionResearchModel())
    sections = []
    trace = []
    error = None
    stage = None
    result = None
    try:
        try:
            started = time.monotonic()
            for index, (heading, focus) in enumerate(zip(case["outline"], plan["focus"])):
                stage = f"research:{index}"
                if time.monotonic() - started >= 2 * budget.deadline_seconds + 60:
                    raise ValueError("COMPLEX_TIME_BUDGET_EXCEEDED")
                task = ResearchTask(task_id=f"{case['name']}:section:{index}",
                                    goal=f"{heading}。{focus}", source_ids=frozenset(source_ids),
                                    max_model_calls=budget.max_model_calls,
                                    max_tool_calls=budget.max_tool_calls,
                                    deadline_seconds=budget.deadline_seconds,
                                    max_context_chars=budget.max_context_chars,
                                    max_reported_tokens=budget.max_reported_tokens)
                found = run_research_task(task, subject, documents, research)
                trace.append({"agent": "research", "section": index,
                              "status": found["status"], "error_code": found["error_code"],
                              "model_calls": found["model_calls"],
                              "tool_calls": found["tool_calls"], "steps": found["trace"]})
                if found["status"] != "evidence_ready":
                    raise ValueError(found["error_code"] or "RESEARCH_NO_EVIDENCE")
                sections.append(found)
            if not all(research_evidence_current(found, source_ids, subject, documents)
                       for found in sections):
                raise ValueError("RESEARCH_SOURCE_UNAVAILABLE")
            stage = "document"
            evidence = [found["evidence"] for found in sections]
            quotes = [items[0]["quote"] for items in evidence]
            output = model.complete("document", {
                "goal": case["question"], "focus": plan["focus"], "quotes": quotes,
                "kind": "docx", "section_count": len(sections),
                "sections": [{"number": index + 1, "focus": focus, "quote": quote}
                             for index, (focus, quote) in enumerate(zip(plan["focus"], quotes))],
                "evidence_sections": evidence,
            })
            texts = output.get("drafts")
            if (not isinstance(texts, list) or len(texts) != len(sections)
                    or any(not isinstance(text, str) or not text.strip() or len(text) > 400
                           for text in texts)):
                raise ValueError("MODEL_OUTPUT_INVALID")
            if not all(research_evidence_current(found, source_ids, subject, documents)
                       for found in sections):
                raise ValueError("RESEARCH_SOURCE_UNAVAILABLE")
            drafts = [draft.copy() for draft in item["section_drafts"]]
            for draft, text, entries in zip(drafts, texts, evidence):
                draft["ai_quote"] = entries[0]["quote"]
                draft["ai_evidence"] = entries
                draft["ai_text"] = text
            trace.append({"agent": "document", "section_count": len(drafts),
                          "model_calls": 1})
            result = artifacts.commit_collaboration(subject, item["id"], documents, drafts, trace,
                                                    item["draft_token"], "complex-planned-react")
        except Exception as exc:
            error = str(exc) if str(exc).isupper() else type(exc).__name__
        return result, {"error_code": error, "stage": stage,
                        "model_calls": len(model.calls) + research.calls,
                        "usage": model.usage_records + research.usage_records,
                        "trace": trace,
                        "docx_valid": _docx_valid(artifacts, result, subject, documents)}
    finally:
        artifacts._db.close()


def _docx_valid(artifacts: ArtifactRepository, result: dict | None, subject,
                documents: DocumentRepository) -> bool:
    if result is None:
        return False
    try:
        confirmed = artifacts.confirm(subject, result["id"], documents,
                                      result["outline"], result["draft_token"])
        download = artifacts.download(subject, result["id"], documents) if confirmed else None
        return bool(download and download[1][:2] == b"PK"
                    and Document(io.BytesIO(download[1])).paragraphs)
    except Exception:
        return False


def _checks(result: dict | None, case: dict, id_by_key: dict[str, str]) -> list[dict]:
    drafts = result["section_drafts"] if result else []
    checks = []
    for fact in case["required_facts"]:
        index = fact["section_index"]
        draft = drafts[index] if index < len(drafts) else {}
        text = "".join(draft.get("ai_text", "").split())
        accepted = [fact["phrase"], *fact.get("accepted_draft_phrases", [])]
        matches = any("".join(phrase.split()) in text for phrase in accepted)
        quoted = any(
            entry["citation"]["document_id"] == id_by_key[fact["source_key"]]
            and "".join(fact["phrase"].split()) in "".join(entry["quote"].split())
            for entry in draft.get("ai_evidence", []))
        checks.append({"section": index, "source": fact["source_key"],
                       "fact": fact["phrase"], "in_draft": matches, "in_quote": quoted})
    return checks


def evaluate_case(case: dict, *, live: bool = False,
                  order: tuple[str, str] = VARIANTS,
                  budget: ResearchBudget | None = None) -> dict:
    if set(order) != set(VARIANTS) or len(order) != 2:
        raise ValueError("INVALID_COMPLEX_VARIANTS")
    subject = SUBJECTS[case["role"]]
    budget = budget or ResearchBudget()
    documents, source_ids, key_by_id, _ = _prepare_case(case, subject)
    planner = ObservedModel(OpenAICollaborationModel() if live else SyntheticModel())
    try:
        focus, plan = _plan(case, planner)
        id_by_key = {key: document_id for document_id, key in key_by_id.items()}
        rows = []
        for variant in order:
            started = time.perf_counter()
            result, detail = (_fixed(case, subject, documents, source_ids, plan, live=live)
                              if variant == "fixed" else
                              _planned_react(case, subject, documents, source_ids, plan,
                                             live=live, budget=budget))
            checks = _checks(result, case, id_by_key)
            valid = bool(result and _evidence_valid(result, subject, documents))
            rows.append({
                "variant": variant, "status": "completed" if result else "failed",
                "stage": detail["stage"], "error_code": detail["error_code"],
                "fact_checks": checks, "facts_in_draft": sum(row["in_draft"] for row in checks),
                "facts_in_quotes": sum(row["in_quote"] for row in checks),
                "citation_supported": valid, "docx_valid": detail["docx_valid"],
                "passed": bool(valid and detail["docx_valid"]
                               and all(row["in_draft"] and row["in_quote"] for row in checks)),
                "model_calls_including_shared_plan": detail["model_calls"] + len(planner.calls),
                "reported_input_tokens_including_shared_plan": sum(
                    record["input_tokens"] for record in detail["usage"] + planner.usage_records),
                "reported_output_tokens_including_shared_plan": sum(
                    record["output_tokens"] for record in detail["usage"] + planner.usage_records),
                "usage_reported_calls": len(detail["usage"] + planner.usage_records),
                "latency_ms_excluding_shared_plan": round((time.perf_counter() - started) * 1000, 2),
                "drafts": [draft.get("ai_text", "") for draft in result["section_drafts"]] if result else [],
                "trace": detail["trace"],
            })
        return {"case": case["name"], "outline": case["outline"],
                "plan_focus": focus, "planner_calls": len(planner.calls),
                "research_budget": budget.__dict__,
                "planner_elapsed_ms": plan["elapsed_ms"], "execution_order": list(order),
                "results": rows}
    finally:
        documents.close()


def evaluate_suite(cases: list[dict], *, live: bool = False,
                   dataset_sha256: str | None = None,
                   budget: ResearchBudget | None = None,
                   dataset_name: str = CASES.name) -> dict:
    if not cases or len({case["name"] for case in cases}) != len(cases):
        raise ValueError("INVALID_COMPLEX_SUITE")
    reports = []
    budget = budget or ResearchBudget()
    for index, case in enumerate(cases):
        order = VARIANTS if index % 2 == 0 else tuple(reversed(VARIANTS))
        try:
            report = evaluate_case(case, live=live, order=order, budget=budget)
        except Exception as exc:
            code = str(exc) if str(exc).isupper() else type(exc).__name__
            report = {"case": case["name"], "execution_order": list(order),
                      "plan_error": code, "results": [
                          {"variant": variant, "status": "not_started",
                           "stage": "planner", "error_code": code,
                           "facts_in_draft": 0, "facts_in_quotes": 0,
                           "model_calls_including_shared_plan": 1,
                           "reported_input_tokens_including_shared_plan": 0,
                           "reported_output_tokens_including_shared_plan": 0,
                           "latency_ms_excluding_shared_plan": 0,
                           "passed": False} for variant in order]}
        reports.append(report)
        if live:
            print(f"completed {index + 1}/{len(cases)}: {case['name']}",
                  file=sys.stderr, flush=True)
    summary = {}
    for variant in VARIANTS:
        rows = [row for report in reports for row in report["results"]
                if row["variant"] == variant]
        summary[variant] = {
            "passed": sum(row["passed"] for row in rows), "runs": len(rows),
            "facts_in_draft": sum(row["facts_in_draft"] for row in rows),
            "facts_in_quotes": sum(row["facts_in_quotes"] for row in rows),
            "model_calls_including_shared_plan": sum(row["model_calls_including_shared_plan"] for row in rows),
            "reported_input_tokens_including_shared_plan": sum(
                row["reported_input_tokens_including_shared_plan"] for row in rows),
            "reported_output_tokens_including_shared_plan": sum(
                row["reported_output_tokens_including_shared_plan"] for row in rows),
            "median_sequential_ms_excluding_shared_plan": round(statistics.median(
                row["latency_ms_excluding_shared_plan"] for row in rows), 2),
        }
    return {"dataset": dataset_name, "dataset_sha256": dataset_sha256,
            "research_budget": budget.__dict__,
            "run_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME if live else "deterministic_fake", "real_model_execution": live,
            "semantic_quality_measured": False, "performance_benchmark": False,
            "note": "One shared generated plan per case. Exact phrase and quote checks are not "
                    "independent semantic review. Latency is sequential, not concurrent p95. "
                    "Provider usage is self-reported. The two paths may receive different "
                    "model samples and the fixed path sees fewer excerpt candidates.",
            "summary": summary, "reports": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Call the configured model once per path and case")
    parser.add_argument("--expanded-budget", action="store_true",
                        help="Use the larger research-only budget for a diagnostic rerun")
    parser.add_argument("--quality-holdout", action="store_true",
                        help="Run the separate, previously unused quality-priority dataset")
    parser.add_argument("--repair-holdout", action="store_true",
                        help="Run the frozen post-repair quality dataset")
    parser.add_argument("--fixed-repair-holdout", action="store_true",
                        help="Run the frozen fixed-path repair dataset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sum((args.quality_holdout, args.repair_holdout, args.fixed_repair_holdout)) > 1:
        parser.error("Choose only one holdout")
    dataset = (FIXED_REPAIR_CASES if args.fixed_repair_holdout else
               REPAIR_HOLDOUT_CASES if args.repair_holdout else
               QUALITY_HOLDOUT_CASES if args.quality_holdout else CASES)
    data = dataset.read_bytes()
    cases = json.loads(data)
    report = evaluate_suite(cases, live=args.live,
                            dataset_sha256=hashlib.sha256(data).hexdigest(),
                            budget=EXPANDED_BUDGET if args.expanded_budget else None,
                            dataset_name=dataset.name)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
