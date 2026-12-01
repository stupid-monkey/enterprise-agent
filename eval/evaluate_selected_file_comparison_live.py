"""One-pass live comparison and first-event timing check against frozen cases."""

import hashlib
import json
import os
import time
from pathlib import Path

import httpx


CASES_PATH = Path(os.getenv("EVAL_CASES_PATH", "eval/selected_file_comparison_cases_2026_11_30.json"))
OUTPUT_PATH = Path(os.getenv("EVAL_OUTPUT", "eval/selected_file_comparison_live_2026_11_30.json"))
BASE = os.getenv("EVAL_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
USERNAME = os.getenv("EVAL_USERNAME", "manager")


def run_case(client: httpx.Client, case: dict, documents: dict[str, str]) -> dict:
    ids = [documents[title] for title in case["titles"]]
    started = time.perf_counter()
    observed = []
    with client.stream("POST", BASE + "/api/v1/conversations/answers/stream", json={
            "question": case["question"], "mode": "extract",
            "selected_document_ids": ids}) as response:
        response.raise_for_status()
        header_ms = round((time.perf_counter() - started) * 1000)
        for line in response.iter_lines():
            if line.startswith("data: "):
                observed.append({"at_ms": round((time.perf_counter() - started) * 1000),
                                 "event": json.loads(line[6:])})
    events = [item["event"] for item in observed]
    final = events[-1]
    answer = final.get("answer", {})
    paragraphs = answer.get("paragraphs", [])
    citations = answer.get("citations", [])
    cited_titles = [item["title"] for item in citations]
    comparison = bool(paragraphs and paragraphs[0].startswith("对比结论："))
    combined = "\n".join(paragraphs)
    expected_status = case.get("expected_status",
                               "general" if case["id"] == "general_with_selection" else "answered")
    checks = {
        "completed": final.get("type") == "done",
        "status": answer.get("status") == expected_status,
        "citation_count": len(citations) == case["expected_citations"],
        "citation_scope": set(cited_titles).issubset(case["titles"]),
        "comparison": comparison == case["expect_comparison"],
        "terms": all(term.casefold() in combined.casefold()
                     for term in case["required_terms"]),
        "early_progress": (expected_status == "general" or
                           any(item["event"].get("type") == "progress" for item in observed)),
    }
    def first_ms(kind: str) -> int | None:
        return next((item["at_ms"] for item in observed
                     if item["event"].get("type") == kind), None)
    return {"id": case["id"], "checks": checks,
            "passed": all(checks.values()), "header_ms": header_ms,
            "first_event_ms": observed[0]["at_ms"] if observed else None,
            "first_progress_ms": first_ms("progress"),
            "first_delta_ms": first_ms("delta"),
            "total_ms": round((time.perf_counter() - started) * 1000),
            "event_types": [item.get("type") for item in events
                            if item.get("type") != "delta"],
            "status": answer.get("status"), "cited_titles": cited_titles,
            "citation_excerpts": [item.get("excerpt", "") for item in citations],
            "paragraphs": paragraphs}


def main() -> None:
    source = CASES_PATH.read_bytes()
    cases = json.loads(source.decode("utf-8"))
    selected = set(os.getenv("EVAL_CASES", "").split(","))
    if "" not in selected:
        cases = [case for case in cases if case["id"] in selected]
    with httpx.Client(timeout=120) as client:
        login = client.post(BASE + "/api/v1/auth/login", json={
            "username": USERNAME, "password": os.environ["EVAL_PASSWORD"]})
        login.raise_for_status()
        client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
        listing = client.get(BASE + "/api/v1/documents")
        listing.raise_for_status()
        documents = {item["title"]: item["id"] for item in listing.json()}
        results = []
        for case in cases:
            result = run_case(client, case, documents)
            results.append(result)
            print(json.dumps({key: result[key] for key in (
                "id", "passed", "checks", "first_event_ms", "first_delta_ms",
                "total_ms", "paragraphs")}, ensure_ascii=False), flush=True)
    report = {"case_sha256": hashlib.sha256(source).hexdigest(),
              "passed": sum(row["passed"] for row in results),
              "total": len(results), "results": results}
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {OUTPUT_PATH}: {report['passed']}/{report['total']}")


if __name__ == "__main__":
    main()
