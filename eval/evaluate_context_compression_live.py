"""One-pass synthetic long-conversation quality comparison using the configured model."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from app.api.context_compression import compress_general_turns
from app.api.general_chat import OpenAIGeneralResponder
from app.llm.client import create_llm_client


CASES = Path(__file__).with_name("context_compression_live_cases.json")


def evaluate() -> dict:
    from os import getenv

    cases = json.loads(CASES.read_text(encoding="utf-8"))
    client = create_llm_client(timeout=35, max_retries=0)
    model = getenv("GENERAL_OPENAI_MODEL", "gpt-4.1-mini")
    style = getenv("GENERAL_API_STYLE", "responses")
    responder = OpenAIGeneralResponder(client, model, style)
    rows = []
    for index, case in enumerate(cases):
        old_turn = {"mode": "general", "question": case["old"],
                    "answer": {"status": "general", "paragraphs": ["已记录。"]}}
        filler = [{"mode": "general", "question": f"普通话题 {number}，我们稍后再说。",
                   "answer": {"status": "general", "paragraphs": ["好的。"]}}
                  for number in range(8)]
        history = [(f"普通话题 {number}，我们稍后再说。", "好的。") for number in range(2, 8)]
        summary = compress_general_turns([old_turn, *filler[:2]], case["question"])
        if case["expected"] not in summary:
            raise AssertionError(f"Case {index} lost required context before model call")
        results = {}
        for path, profile in (("recent_only", {}), ("compressed", {"_conversation_summary": summary})):
            started = time.perf_counter()
            try:
                answer = "".join(responder.stream(case["question"], history, profile)).strip()
                error = None
            except Exception as exc:
                answer = ""
                error = type(exc).__name__
            results[path] = {"answer": answer, "contains_expected": case["expected"] in answer,
                             "elapsed_ms": round((time.perf_counter() - started) * 1000),
                             "error_type": error}
        rows.append({"case": index, "question": case["question"], "expected": case["expected"],
                     "summary_chars": len(summary), **results})
    return {"dataset": CASES.name, "dataset_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
            "model": model, "api_style": style, "cases": len(rows),
            "recent_only_exact": sum(row["recent_only"]["contains_expected"] for row in rows),
            "compressed_exact": sum(row["compressed"]["contains_expected"] for row in rows),
            "recent_only_median_ms": statistics.median(row["recent_only"]["elapsed_ms"] for row in rows),
            "compressed_median_ms": statistics.median(row["compressed"]["elapsed_ms"] for row in rows),
            "rows": rows,
            "limitations": "Synthetic user facts; exact-string scoring misses paraphrases and may credit guesses. Stream API does not expose reliable token usage here. Sequential calls are not concurrency p95, and provider billing is not measured."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a first-run report")
    report = evaluate()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
