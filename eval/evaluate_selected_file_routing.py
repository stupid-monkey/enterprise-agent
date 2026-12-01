"""One-pass selected-file intent and latency check; no answer generation."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from app.api.collaboration import OpenAICollaborationModel
from app.api.file_conversation import classify_selected_intent
from app.llm.client import MODEL_NAME


DEFAULT_TITLE = "Apache DolphinScheduler 项目介绍（官方公开文档）"


def percentile(values: list[int], quantile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * quantile))]


def evaluate(cases_path: Path) -> dict:
    source = cases_path.read_bytes()
    cases = json.loads(source.decode("utf-8"))
    model = OpenAICollaborationModel()
    rows = []
    for case in cases:
        started = time.perf_counter()
        titles = case.get("file_titles", [DEFAULT_TITLE])
        predicted = classify_selected_intent(case["question"], titles, model)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        rows.append({"id": case["id"], "expected": case["expected"],
                     "predicted": predicted, "correct": predicted == case["expected"],
                     "latency_ms": elapsed_ms})
        print(f"{case['id']}: expected={case['expected']} predicted={predicted} "
              f"latency_ms={elapsed_ms}", flush=True)
    latencies = [row["latency_ms"] for row in rows]
    return {"corpus_sha256": hashlib.sha256(source).hexdigest(),
            "model": MODEL_NAME, "case_count": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "median_ms": round(statistics.median(latencies)),
            "p95_ms": percentile(latencies, 0.95), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("eval/selected_file_routing_cases_2026_11_30.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/selected_file_routing_2026_11_30.json"))
    args = parser.parse_args()
    result = evaluate(args.cases)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, ensure_ascii=False))
