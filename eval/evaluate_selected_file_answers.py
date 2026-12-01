"""Focused live smoke check for selected-file routing and broad comparison."""

import json
import os
import time

import httpx


BASE = os.getenv("EVAL_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
USERNAME = os.getenv("EVAL_USERNAME", "manager")
PASSWORD = os.environ["EVAL_PASSWORD"]


def events_from(response: httpx.Response) -> list[dict]:
    response.raise_for_status()
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ")]


with httpx.Client(timeout=90) as client:
    login = client.post(BASE + "/api/v1/auth/login", json={
        "username": USERNAME, "password": PASSWORD})
    login.raise_for_status()
    client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
    documents = client.get(BASE + "/api/v1/documents")
    documents.raise_for_status()
    titles = {item["title"]: item["id"] for item in documents.json()}
    first = titles["Apache DolphinScheduler 项目介绍（官方公开文档）"]
    second = titles["Apache DolphinScheduler 系统架构（官方公开文档）"]
    cases = [
        ("general", "Python 是什么？", [first]),
        ("single", "请概括这份文件", [first]),
        ("comparison", "比较这两份文件的重点", [first, second]),
        ("specific_comparison", "这两份文件分别如何描述 DAG 工作流？", [first, second]),
        ("implicit_difference", "这两份文件有什么区别？", [first, second]),
    ]
    selected_cases = set(os.getenv("EVAL_CASES", "").split(","))
    results = []
    for name, question, ids in cases:
        if "" not in selected_cases and name not in selected_cases:
            continue
        started = time.perf_counter()
        response = client.post(BASE + "/api/v1/conversations/answers/stream", json={
            "question": question, "mode": "extract", "selected_document_ids": ids})
        events = events_from(response)
        final = events[-1]
        answer = final.get("answer", {})
        result = {"case": name, "elapsed_ms": round((time.perf_counter() - started) * 1000),
                  "intent": final.get("intent"), "status": answer.get("status"),
                  "citation_count": len(answer.get("citations", [])),
                  "cited_document_ids": [item["document_id"] for item in answer.get("citations", [])],
                  "paragraphs": answer.get("paragraphs", [])}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
