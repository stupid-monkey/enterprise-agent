"""One-pass live routing check over a frozen, synthetic tool task set.

This checks model choice and argument schemas. End-to-end execution, ACL and
idempotency are covered separately by tests/test_agent_tool_registry.py.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from pydantic import ValidationError

from app.agent.tool_registry import TOOL_ARGUMENTS, ToolScope, tool_specs
from app.api.collaboration import OpenAICollaborationModel
from app.llm.client import MODEL_NAME


HERE = Path(__file__).resolve().parent
CASES = HERE / "tool_routing_cases_2026_11_24.json"


def evaluate() -> dict:
    content = CASES.read_bytes()
    cases = json.loads(content)
    model = OpenAICollaborationModel()
    results = []
    for case in cases:
        scope = ToolScope(**{key: tuple(value) if key == "document_ids" else value
                             for key, value in case["scope"].items()})
        started = time.monotonic()
        error = None
        choice = None
        try:
            choice = model.complete("tool_router", {
                "question": case["question"], "allowed_tools": tool_specs(scope)})
            name = choice.get("tool") if isinstance(choice, dict) else None
            if name not in scope.allowed() or set(choice) != {"tool", "arguments"}:
                error = "INVALID_TOOL_CHOICE"
            else:
                TOOL_ARGUMENTS[name].model_validate(choice["arguments"])
        except ValidationError:
            error = "INVALID_TOOL_ARGUMENTS"
        except Exception as exc:
            error = type(exc).__name__
        selected = choice.get("tool") if isinstance(choice, dict) else None
        usage = model.last_usage or {}
        results.append({
            "id": case["id"], "expected_tool": case["expected_tool"],
            "selected_tool": selected, "valid_arguments": error is None,
            "passed": error is None and selected == case["expected_tool"],
            "error_code": error, "elapsed_ms": round((time.monotonic() - started) * 1000),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        })
    return {
        "dataset_sha256": hashlib.sha256(content).hexdigest(),
        "model": MODEL_NAME, "api_style": model.api_style,
        "cases": len(results), "passed": sum(row["passed"] for row in results),
        "total_elapsed_ms": sum(row["elapsed_ms"] for row in results),
        "reported_input_tokens": sum(row["input_tokens"] or 0 for row in results),
        "reported_output_tokens": sum(row["output_tokens"] or 0 for row in results),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=HERE / "tool_routing_live_2026_11_24.json")
    args = parser.parse_args()
    report = evaluate()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "dataset_sha256", "model", "cases", "passed", "total_elapsed_ms",
        "reported_input_tokens", "reported_output_tokens")}, ensure_ascii=False))
