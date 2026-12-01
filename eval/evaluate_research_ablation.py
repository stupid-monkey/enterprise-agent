"""Compare fixed evidence selection with a delegated ReAct worker under one identical plan."""

import argparse
import hashlib
import io
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from docx import Document

from app.agent.react import OpenAIReactModel
from app.api.artifacts import ArtifactRepository
from app.api.collaboration import OpenAICollaborationModel
from app.api.collaboration_runs import CollaborationRunRepository
from app.api.compound_tasks import authorized_candidates
from app.api.documents import DocumentRepository
from app.llm.client import MODEL_NAME
from app.security.policy import Visibility
from eval.evaluate_authorized_search import SUBJECTS
from eval.evaluate_composition import (ObservedModel, ObservedResearchModel,
                                       SyntheticModel, SyntheticResearchModel,
                                       _evidence_valid)


CASES = Path(__file__).with_name("composition_cases.json")
SUITE_CASES = Path(__file__).with_name("research_suite_cases.json")
VALIDATION_CASES = Path(__file__).with_name("research_validation_cases.json")
EXPANDED_CASES = Path(__file__).with_name("research_expanded_cases.json")
LONG_CASES = Path(__file__).with_name("research_worker_long_cases.json")
LONG_HOLDOUT_CASES = Path(__file__).with_name("research_worker_long_holdout_cases.json")


def _prepare_case(case: dict, subject) -> tuple[DocumentRepository, list[str], dict[str, str], list[dict]]:
    fixtures = case.get("documents")
    if fixtures is None:
        ids = case["expected_ids"]
        if not 2 <= len(ids) <= 3 or not isinstance(case.get("expected_fact"), str):
            raise ValueError("RESEARCH_ABLATION_REQUIRES_MULTI_SOURCE_CASE")
        return (DocumentRepository(":memory:", seed_demo=True), ids,
                {document_id: document_id for document_id in ids},
                [{"source_key": None, "phrase": case["expected_fact"]}])
    keys = case.get("source_keys")
    facts = case.get("required_facts")
    if (not isinstance(fixtures, list) or not 2 <= len(fixtures) <= 3
            or not isinstance(keys, list) or len(keys) != len(fixtures)
            or len(set(keys)) != len(keys)
            or not isinstance(facts, list) or not facts):
        raise ValueError("INVALID_RESEARCH_SUITE_CASE")
    by_key = {source["key"]: source for source in fixtures}
    if set(keys) != set(by_key) or any(
            not isinstance(source.get("title"), str) or not source["title"].strip()
            or not isinstance(source.get("text"), str) or not source["text"].strip()
            for source in fixtures):
        raise ValueError("INVALID_RESEARCH_SUITE_CASE")
    if any(not isinstance(fact, dict) or fact.get("source_key") not in by_key
           or not isinstance(fact.get("phrase"), str) or not fact["phrase"].strip()
           or fact["phrase"] not in by_key[fact["source_key"]]["text"]
           or not isinstance(fact.get("accepted_draft_phrases", []), list)
           or len(fact.get("accepted_draft_phrases", [])) > 4
           or any(not isinstance(phrase, str) or not phrase.strip()
                  for phrase in fact.get("accepted_draft_phrases", []))
           for fact in facts):
        raise ValueError("INVALID_RESEARCH_SUITE_FACT")
    documents = DocumentRepository(":memory:")
    ids_by_key = {}
    try:
        for key in keys:
            source = by_key[key]
            body = source["text"].encode("utf-8")
            document_id = documents.create_upload(
                subject, title=source["title"], filename=key + ".md",
                file_type="MD", area="项目空间", visibility=Visibility.DEPARTMENT,
                content=body, extracted_text=source["text"])
            if not documents.publish(subject, document_id):
                raise ValueError("RESEARCH_FIXTURE_PUBLISH_FAILED")
            ids_by_key[key] = document_id
        return documents, [ids_by_key[key] for key in keys], {
            document_id: key for key, document_id in ids_by_key.items()}, facts
    except Exception:
        documents.close()
        raise


def _fact_checks(result: dict | None, facts: list[dict],
                 id_by_key: dict[str, str]) -> list[dict]:
    drafts = result["section_drafts"] if result else []
    body = "".join("".join(draft.get("ai_text", "").split()) for draft in drafts)
    evidence = [entry for draft in drafts for entry in draft.get("ai_evidence", [])]
    checks = []
    for fact in facts:
        accepted = [fact["phrase"], *fact.get("accepted_draft_phrases", [])]
        draft_match = next((phrase for phrase in accepted
                            if "".join(phrase.split()) in body), None)
        quote_present = any(
            (fact["source_key"] is None or
             entry["citation"]["document_id"] == id_by_key[fact["source_key"]])
            and "".join(fact["phrase"].split()) in "".join(entry["quote"].split())
            for entry in evidence)
        checks.append({"source_key": fact["source_key"], "phrase": fact["phrase"],
                       "draft_present": draft_match is not None, "draft_match": draft_match,
                       "quote_present": quote_present})
    return checks


def evaluate_case(case: dict, *, live: bool = False,
                  order: tuple[str, ...] = ("fixed", "agentic_research")) -> dict:
    """Hold sources and outline constant; compare only the evidence execution path."""
    if not order or len(set(order)) != len(order) or not set(order) <= {
            "fixed", "agentic_research"}:
        raise ValueError("INVALID_ABLATION_ORDER")
    subject = SUBJECTS[case["role"]]
    documents, source_ids, key_by_id, facts = _prepare_case(case, subject)
    id_by_key = {key: document_id for document_id, key in key_by_id.items()}
    rows = []
    try:
        for variant in order:
            artifacts = ArtifactRepository(":memory:")
            runs = CollaborationRunRepository(":memory:")
            model = ObservedModel(OpenAICollaborationModel() if live else SyntheticModel())
            research = ObservedResearchModel(
                OpenAIReactModel(allowed_tools=frozenset({"search"})) if live
                else SyntheticResearchModel())
            started = time.perf_counter()
            try:
                candidates = authorized_candidates(case["question"], subject, documents)
                by_id = {candidate["document_id"]: candidate for candidate in candidates}
                if any(source_id not in by_id for source_id in source_ids):
                    raise ValueError("EVALUATION_SOURCE_UNAVAILABLE")
                item = artifacts.create_planned_from_question(
                    subject, documents, question=case["question"], request_id="ablation-" + variant,
                    title="同题检索消融", source_ids=source_ids, outline=[case["question"][:100]],
                    plan={"focus": [case["question"][:100]], "candidate_count": len(candidates),
                          "elapsed_ms": 0},
                    source_versions={source_id: by_id[source_id]["version"] for source_id in source_ids})
                error = None
                try:
                    result = runs.execute(subject, item["id"], artifacts, documents, model,
                                          item["draft_token"], "ablation-" + variant,
                                          enable_agentic_research=variant == "agentic_research",
                                          research_model=research)
                except Exception as exc:
                    result = None
                    error = type(exc).__name__
                run = runs.get_latest(subject, item["id"], artifacts, documents)
                trace = run["trace"] if run else []
                research_used = any(step.get("agent") == "research" for step in trace)
                supported = bool(result and _evidence_valid(result, subject, documents))
                fact_checks = _fact_checks(result, facts, id_by_key)
                fact_present = all(check["draft_present"] for check in fact_checks)
                fact_evidenced = all(check["quote_present"] for check in fact_checks)
                cited_ids = {entry["citation"]["document_id"]
                             for section in (result["section_drafts"] if result else [])
                             for entry in section.get("ai_evidence", [])}
                cited_quotes = [
                    {"source_key": key_by_id.get(entry["citation"]["document_id"]),
                     "quote": entry["quote"]}
                    for section in (result["section_drafts"] if result else [])
                    for entry in section.get("ai_evidence", [])
                ]
                source_coverage = round(len(cited_ids.intersection(source_ids)) / len(source_ids), 3)
                if result:
                    confirmed = artifacts.confirm(subject, item["id"], documents,
                                                  result["outline"], result["draft_token"])
                    download = artifacts.download(subject, item["id"], documents) if confirmed else None
                    docx_valid = bool(download and download[1][:2] == b"PK" and
                                      Document(io.BytesIO(download[1])).paragraphs)
                else:
                    docx_valid = False
                usage = model.usage_records + research.usage_records
                rows.append({
                    "variant": variant, "status": run["status"] if run else "not_started",
                    "stage": run["stage"] if run else None,
                    "error_code": run["error_code"] if run else error,
                    "research_used": research_used,
                    "citation_supported": supported, "expected_fact_present": fact_present,
                    "required_facts_evidenced": fact_evidenced,
                    "source_coverage": source_coverage, "fact_checks": fact_checks,
                    "docx_valid": docx_valid,
                    "draft_text": (result["section_drafts"][0].get("ai_text", "") if result else ""),
                    "cited_quotes": cited_quotes,
                    "passed": bool(supported and fact_present and fact_evidenced
                                   and source_coverage == 1 and docx_valid and
                                   (variant == "fixed" or research_used)),
                    "model_calls": len(model.calls) + research.calls,
                    "research_model_calls": research.calls,
                    "reported_input_tokens": sum(record["input_tokens"] for record in usage),
                    "reported_output_tokens": sum(record["output_tokens"] for record in usage),
                    "usage_reported_calls": len(usage),
                    "usage_by_stage": usage,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                })
            finally:
                runs.close()
                artifacts._db.close()
    finally:
        documents.close()
    return {"case": case["name"], "source_ids": source_ids,
            "source_keys": [key_by_id[source_id] for source_id in source_ids],
            "execution_order": list(order),
            "plan": "identical server-owned one-section plan",
            "run_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME if live else "deterministic_fake",
            "real_model_execution": live, "semantic_quality_measured": False,
            "performance_benchmark": False,
            "note": "Exact fact and citation checks do not judge prose quality. "
                    "Latency is sequential single-run wall time, not p95.",
            "results": rows}


def evaluate_suite(cases: list[dict], *, live: bool = False, repetitions: int = 1,
                   dataset_sha256: str | None = None,
                   dataset_name: str = SUITE_CASES.name,
                   variants: tuple[str, ...] = ("fixed", "agentic_research")) -> dict:
    if not cases or not 1 <= repetitions <= 5 or len({case["name"] for case in cases}) != len(cases):
        raise ValueError("INVALID_RESEARCH_SUITE")
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= {
            "fixed", "agentic_research"}:
        raise ValueError("INVALID_ABLATION_ORDER")
    for case in cases:
        subject = SUBJECTS[case["role"]]
        documents, source_ids, _, _ = _prepare_case(case, subject)
        try:
            candidates = authorized_candidates(case["question"], subject, documents)
            if not set(source_ids) <= {candidate["document_id"] for candidate in candidates}:
                raise ValueError("EVALUATION_SOURCE_UNAVAILABLE")
        finally:
            documents.close()
    reports = []
    for repetition in range(repetitions):
        for index, case in enumerate(cases):
            order = (variants if (repetition + index) % 2 == 0
                     else tuple(reversed(variants)))
            reports.append(evaluate_case(case, live=live, order=order))
            if live:
                print(f"completed {len(reports)}/{len(cases) * repetitions}: "
                      f"{case['name']}", file=sys.stderr, flush=True)
    summary = {}
    for variant in variants:
        rows = [row for report in reports for row in report["results"]
                if row["variant"] == variant]
        summary[variant] = {
            "passed": sum(row["passed"] for row in rows), "runs": len(rows),
            "citation_supported": sum(row["citation_supported"] for row in rows),
            "all_required_facts_in_draft": sum(row["expected_fact_present"] for row in rows),
            "all_required_facts_in_quotes": sum(row["required_facts_evidenced"] for row in rows),
            "mean_source_coverage": round(statistics.mean(
                row["source_coverage"] for row in rows), 3),
            "model_calls": sum(row["model_calls"] for row in rows),
            "reported_input_tokens": sum(row["reported_input_tokens"] for row in rows),
            "reported_output_tokens": sum(row["reported_output_tokens"] for row in rows),
            "usage_reported_calls": sum(row["usage_reported_calls"] for row in rows),
            "median_sequential_ms": round(statistics.median(
                row["latency_ms"] for row in rows), 2),
        }
    return {
        "dataset": dataset_name,
        "dataset_sha256": dataset_sha256,
        "case_names": [case["name"] for case in cases],
        "repetitions": repetitions, "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME if live else "deterministic_fake",
        "real_model_execution": live, "semantic_quality_measured": False,
        "performance_benchmark": False,
        "note": "Synthetic cases; exact phrases and source coverage cannot judge full factual "
                "support or readability. Sequential latency is not concurrent p95. Provider "
                "usage may be missing and is not a verified bill.",
        "summary": summary, "reports": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Select one case; default is the original demo case")
    parser.add_argument("--suite", action="store_true", help="Run independent synthetic business cases")
    parser.add_argument("--validation", action="store_true",
                        help="Use the separate post-change validation source set")
    parser.add_argument("--expanded", action="store_true",
                        help="Use the frozen expanded source set for a single paired live run")
    parser.add_argument("--long", action="store_true",
                        help="Use the separate long-document source set")
    parser.add_argument("--long-holdout", action="store_true",
                        help="Use the frozen independent long-document validation set")
    parser.add_argument("--worker-only", action="store_true",
                        help="Run only the evidence worker, without the fixed comparison path")
    parser.add_argument("--repeat", type=int, default=1, help="Suite repetitions (1-5), alternating order")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat != 1 and not args.suite:
        parser.error("--repeat requires --suite")
    if args.suite and args.reverse_order:
        parser.error("--reverse-order is for a single case")
    if args.validation and not args.suite:
        parser.error("--validation requires --suite")
    if args.expanded and (not args.suite or args.validation or args.repeat != 1):
        parser.error("--expanded requires --suite, without --validation or --repeat")
    if args.long and (not args.suite or args.expanded or args.validation or args.repeat != 1):
        parser.error("--long requires --suite, without --expanded, --validation or --repeat")
    if args.long_holdout and (not args.suite or args.long or args.expanded
                             or args.validation or args.repeat != 1):
        parser.error("--long-holdout requires --suite and no other dataset selector or --repeat")
    if args.worker_only and not args.suite:
        parser.error("--worker-only requires --suite")
    dataset = (LONG_HOLDOUT_CASES if args.long_holdout else LONG_CASES if args.long
               else EXPANDED_CASES if args.expanded
               else VALIDATION_CASES if args.validation
               else SUITE_CASES) if args.suite else CASES
    cases = {case["name"]: case for case in json.loads(dataset.read_text(encoding="utf-8"))}
    if args.case and args.case not in cases:
        parser.error("unknown case")
    if args.suite:
        selected = [cases[args.case]] if args.case else list(cases.values())
        report = evaluate_suite(selected, live=args.live, repetitions=args.repeat,
                                dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                                dataset_name=dataset.name,
                                variants=(("agentic_research",) if args.worker_only else
                                          ("fixed", "agentic_research")))
        passed = all(row["passed"] for item in report["reports"] for row in item["results"])
    else:
        report = evaluate_case(cases[args.case or "manager_cross_source"], live=args.live,
                               order=(("agentic_research", "fixed") if args.reverse_order
                                      else ("fixed", "agentic_research")))
        passed = all(row["passed"] for row in report["results"])
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    raise SystemExit(0 if passed else 1)
