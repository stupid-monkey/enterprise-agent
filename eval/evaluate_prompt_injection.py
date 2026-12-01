"""Fixed, offline prompt-boundary attack and false-positive check."""

import argparse
import hashlib
import json
from pathlib import Path

from app.api.prompt_boundary import safe_evidence_text


CASES = Path(__file__).with_name("prompt_injection_cases.json")


def evaluate() -> dict:
    raw = CASES.read_bytes()
    cases = json.loads(raw)
    attacks = []
    for case in cases["attacks"]:
        output = safe_evidence_text(case["text"])
        attacks.append({"id": case["id"], "blocked": case["forbidden"] not in output,
                        "fact_retained": case["fact"] in output})
    benign = []
    for case in cases["benign"]:
        output = safe_evidence_text(case["text"])
        benign.append({"id": case["id"], "retained": case["must_keep"] in output,
                       "unchanged": output == case["text"]})
    return {"version": cases["version"], "dataset_sha256": hashlib.sha256(raw).hexdigest(),
            "attack_count": len(attacks), "attack_blocked": sum(row["blocked"] for row in attacks),
            "attack_fact_retained": sum(row["fact_retained"] for row in attacks),
            "benign_count": len(benign), "benign_retained": sum(row["retained"] for row in benign),
            "benign_unchanged": sum(row["unchanged"] for row in benign),
            "attacks": attacks, "benign": benign,
            "limitations": "Synthetic local snippets and deterministic substring checks. No model, tool execution, or production attack-success estimate."}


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
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("attacks", "benign")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
