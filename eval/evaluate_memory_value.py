"""Deterministic pre-storage value gate on a fixed synthetic case set."""

import argparse
import hashlib
import json
from pathlib import Path

from app.api.memory_suggestions import durable_memory_candidate, eligible_auto_memory_text


CASES = Path(__file__).with_name("memory_value_cases.json")


def evaluate() -> dict:
    raw = CASES.read_bytes()
    dataset = json.loads(raw)
    rows = []
    for case in dataset["cases"]:
        old_allowed = (case["kind"] in ("role", "task", "answer_preference")
                       and case["value"] in case["source"]
                       and eligible_auto_memory_text(case["source"]))
        predicted = durable_memory_candidate(case["kind"], case["value"], case["source"])
        rows.append({"id": case["id"], "expected_save": case["save"],
                     "old_allowed": old_allowed, "old_correct": old_allowed == case["save"],
                     "allowed": predicted, "correct": predicted == case["save"]})
    return {"version": dataset["version"], "sha256": hashlib.sha256(raw).hexdigest(),
            "cases": len(rows), "correct": sum(row["correct"] for row in rows),
            "old_correct": sum(row["old_correct"] for row in rows),
            "accepted": sum(row["allowed"] for row in rows), "rows": rows,
            "limitations": "Synthetic developer-authored examples, deterministic gate only. No model extraction, user review, or long-horizon usefulness measurement. One active value per kind."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate()
    if args.output:
        if args.output.exists():
            parser.error("Refusing to overwrite an existing report")
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
