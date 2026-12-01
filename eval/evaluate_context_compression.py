"""One deterministic offline comparison of bounded context versus recent-only history."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from app.agent.react import ReactLimits, _compact_observations, run_react
from app.api.context_compression import compress_general_turns
from app.api.documents import DocumentRepository
from app.security.policy import Classification, Subject, UserRole, Visibility


CASES = Path(__file__).with_name("context_compression_cases.json")


def evaluate() -> dict:
    dataset_sha256 = hashlib.sha256(CASES.read_bytes()).hexdigest()
    rows = []
    samples = []
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        answer = {"status": "general", "paragraphs": ["已记录。"]}
        older = [{"mode": "general", "question": case["old"], "answer": answer}]
        older.extend({"mode": "general", "question": f"普通闲聊第 {index} 轮，今天阅读了材料。",
                      "answer": answer} for index in range(8))
        recent = [(f"近期闲聊第 {index} 轮。", "好的。") for index in range(6)]
        started = time.perf_counter()
        summary = compress_general_turns(older, case["question"])
        samples.append((time.perf_counter() - started) * 1000)
        baseline = " ".join(question + answer for question, answer in recent)
        new_context = baseline + summary
        rows.append({"question": case["question"],
                     "old_retained": case["required"] in baseline,
                     "new_retained": case["required"] in new_context,
                     "baseline_chars": len(baseline), "new_chars": len(new_context),
                     "summary_chars": len(summary)})

    employee = Subject("context-eval-user", "context-eval-org", frozenset(),
                       Classification.INTERNAL)
    manager = Subject("context-eval-manager", "context-eval-org", frozenset(),
                      Classification.CONFIDENTIAL, role=UserRole.DEPARTMENT_MANAGER)
    repository = DocumentRepository(":memory:")
    try:
        body = "审批决定：先核对来源版本。" + "背景说明不影响审批结论。" * 42
        document_id = repository.create_upload(manager, title="审批决定", filename="decision.txt",
            file_type="TXT", area="测试", visibility=Visibility.ORGANIZATION,
            content=body.encode(), extracted_text=body)
        if not repository.publish(manager, document_id):
            raise AssertionError("Evaluation source was not published")

        class ScriptedModel:
            def __init__(self):
                self.contexts = []

            def decide(self, _question, observations):
                self.contexts.append(observations)
                if not observations:
                    return {"action": "search", "query": "审批决定 来源版本"}
                return {"action": "finish", "quotes": [
                    {"observation_id": "o1", "evidence_index": 0,
                     "quote": "先核对来源版本"}]}

        model = ScriptedModel()
        budget = 600
        result = run_react("审批决定来源版本", employee, repository, model,
                           limits=ReactLimits(max_context_chars=budget))
        original = repository.search_visible(employee, "审批决定 来源版本", limit=3)
        raw = [{"id": "o1", "tool": "search", "query": "审批决定 来源版本",
                "evidence": [{"document_id": hit.document.document_id,
                              "title": hit.document.title, "version": hit.document.version,
                              "location": hit.location, "text": hit.text[:450]} for hit in original]}]
        raw_chars = len(json.dumps({"question": "审批决定来源版本", "observations": raw}, ensure_ascii=False))
        if not original or not raw_chars > budget or result["status"] != "evidence_ready":
            raise AssertionError("Invalid ReAct comparison fixture")
        compacted = model.contexts[1] if len(model.contexts) > 1 else _compact_observations(
            "审批决定来源版本", raw, budget)
        compacted_chars = len(json.dumps(
            {"question": "审批决定来源版本", "observations": compacted}, ensure_ascii=False))
    finally:
        repository.close()

    return {"dataset": CASES.name, "dataset_sha256": dataset_sha256, "cases": len(rows),
            "conversation": {"old_retained": sum(row["old_retained"] for row in rows),
                             "new_retained": sum(row["new_retained"] for row in rows),
                             "median_summary_chars": statistics.median(row["summary_chars"] for row in rows),
                             "median_compaction_ms": round(statistics.median(samples), 3),
                             "rows": rows},
            "react": {"budget_chars": budget, "old_context_chars": raw_chars,
                      "new_context_chars": compacted_chars,
                      "old_would_exceed_budget": raw_chars > budget,
                      "new_status": result["status"],
                      "new_citation_count": len(result["citations"]),
                      "compaction_recorded": any(item.get("reason") == "CONTEXT_COMPACTED"
                                                 for item in result["trace"])},
            "limitations": "Synthetic, deterministic prompts and scripted tool decisions. Character count is not GPT token count. Retention means exact required text is present, not that a model understood it. Timing excludes model and network latency."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    content = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)


if __name__ == "__main__":
    main()
