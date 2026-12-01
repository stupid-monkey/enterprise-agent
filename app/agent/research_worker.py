"""An independently bounded, read-only evidence subtask for complex artifacts."""

from dataclasses import dataclass

from app.agent.react import ReactLimits, ReactModel, ReactToolScope, current_quote, run_react
from app.api.content import split_segments
from app.api.documents import DocumentRepository
from app.security.policy import ResourceAction, Subject


@dataclass(frozen=True)
class ResearchTask:
    task_id: str
    goal: str
    source_ids: frozenset[str]
    max_model_calls: int = 3
    max_tool_calls: int = 2
    deadline_seconds: float = 45.0
    max_context_chars: int = 10000
    max_reported_tokens: int = 20000

    def __post_init__(self) -> None:
        if not self.task_id or len(self.task_id) > 120 or not self.goal.strip():
            raise ValueError("INVALID_RESEARCH_TASK")
        if not 2 <= len(self.source_ids) <= 3:
            raise ValueError("INVALID_RESEARCH_SOURCES")
        ReactToolScope(allowed_tools=frozenset({"search"}), document_ids=self.source_ids)
        if (not 2 <= self.max_model_calls <= 5 or not 1 <= self.max_tool_calls < self.max_model_calls
                or not 0 < self.deadline_seconds <= 120
                or not 1 <= self.max_context_chars <= 24000
                or not 1 <= self.max_reported_tokens <= 60000):
            raise ValueError("INVALID_RESEARCH_BUDGET")


def run_research_task(task: ResearchTask, subject: Subject, documents: DocumentRepository,
                      model: ReactModel) -> dict:
    """Return evidence or an explicit gap; never pass model-selected IDs to storage unverified."""
    source_list = ", ".join(sorted(task.source_ids))
    question = (f"{task.goal}\n本次必须为已选来源 ID {source_list} 各找到一条逐字引句；"
                "若当前片段未包含问题所问的具体条件、责任人或时限，不得以背景文字代替，"
                "请根据观察调整检索词再搜索。")
    source_texts = [documents.text_for(subject, document_id, ResourceAction.USE_FOR_GENERATION)
                    for document_id in sorted(task.source_ids)]
    short_sources = all(source is not None and len(split_segments(source[1])) == 1
                        for source in source_texts)
    result = run_react(
        question, subject, documents, model,
        tool_scope=ReactToolScope(allowed_tools=frozenset({"search"}),
                                  document_ids=task.source_ids),
        limits=ReactLimits(max_model_calls=task.max_model_calls,
                           max_tool_calls=task.max_tool_calls,
                           max_elapsed_seconds=task.deadline_seconds,
                           max_context_chars=task.max_context_chars,
                           max_reported_tokens=task.max_reported_tokens),
        initial_search_query=task.goal[:200].strip(),
        initial_candidates_per_source=1 if short_sources else 5,
    )
    if result["status"] == "failed":
        return {"task_id": task.task_id, "status": "failed", "evidence": [],
                "error_code": result["error_code"], "model_calls": result["model_calls"],
                "tool_calls": result["tool_calls"], "trace": result["trace"]}
    evidence = []
    if result["status"] == "evidence_ready":
        if len(result["paragraphs"]) != len(result["citations"]):
            raise ValueError("RESEARCH_RESULT_INVALID")
        for quote, citation in zip(result["paragraphs"], result["citations"]):
            if citation["document_id"] not in task.source_ids or not quote.strip():
                raise ValueError("RESEARCH_RESULT_INVALID")
            evidence.append({"quote": quote, "citation": citation})
        if (len(evidence) != len(task.source_ids)
                or {entry["citation"]["document_id"] for entry in evidence} != task.source_ids):
            return {"task_id": task.task_id, "status": "failed", "evidence": [],
                    "error_code": "INCOMPLETE_SOURCE_COVERAGE",
                    "model_calls": result["model_calls"], "tool_calls": result["tool_calls"],
                    "trace": result["trace"]}
    elif result["status"] != "no_evidence":
        raise ValueError("RESEARCH_RESULT_INVALID")
    return {"task_id": task.task_id,
            "status": "evidence_ready" if evidence else "no_evidence",
            "evidence": evidence, "error_code": None,
            "model_calls": result["model_calls"], "tool_calls": result["tool_calls"],
            "trace": result["trace"]}


def research_evidence_current(result: dict, source_ids: list[str], subject: Subject | None,
                              documents: DocumentRepository | None) -> bool:
    """Recheck checkpointed quotes before sending them to another model."""
    entries = result.get("evidence")
    if (subject is None or documents is None or result.get("status") != "evidence_ready"
            or not isinstance(entries, list) or len(entries) != len(source_ids)):
        return False
    try:
        if {entry["citation"]["document_id"] for entry in entries} != set(source_ids):
            return False
        return all(
            isinstance(entry["quote"], str) and entry["quote"].strip()
            and current_quote(documents, subject, entry["citation"], entry["quote"])
            for entry in entries
        )
    except (KeyError, TypeError, ValueError):
        return False
