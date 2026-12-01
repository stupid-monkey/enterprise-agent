"""Bounded, user-owned project and work-rule memory selection."""

import hashlib
import re


SCOPED_KINDS = frozenset(("project_decision", "work_rule"))
MAX_SCOPED_FACTS_PER_KIND = 20
PROJECT_NAME = re.compile(r"([\u4e00-\u9fffA-Za-z0-9_-]{2,24}项目)")
GENERIC_PROJECT_NAMES = frozenset(("这个项目", "那个项目", "本项目", "该项目", "我们这个项目"))
DECISION_OPTION = re.compile(
    r"(?:采用|使用|改用|选定|决定采用)\s*([^，,。；;!?！？]{1,35}?)\s*"
    r"(评价协议|部署方案|技术栈|数据库|协议|模型)(?=$|[，,。；;!?！？]|作为|用于)")
DECISION_REPLACEMENT = re.compile(
    r"(评价协议|部署方案|技术栈|数据库|协议|模型)[^。；;!?！？]{0,16}?"
    r"(?:从|由)\s*([\u4e00-\u9fffA-Za-z0-9_-]{1,24})\s*"
    r"(?:改为|调整为|换成|改用)\s*([\u4e00-\u9fffA-Za-z0-9_-]{1,24})"
    r"(?=$|[，,。；;!?！？])")


def memory_scope(value: str) -> str:
    """Use an explicit project name only; never infer a scope from chat history."""
    match = PROJECT_NAME.search(value)
    if match and not any(match.group(1).endswith(generic)
                         for generic in GENERIC_PROJECT_NAMES):
        label = re.sub(r"^(?:我(?:已经|已|现在|正式)?(?:决定|确定)(?:把|将)?|把|将)",
                       "", match.group(1))
        return "project:" + label
    return "general"


def scoped_memory_id(kind: str, value: str) -> str:
    return hashlib.sha256(f"{kind}\0{value.strip().casefold()}".encode()).hexdigest()[:32]


def _same_project_label(stored: str, asked: str) -> bool:
    """Ignore short leading phrasing, but require a substantial common suffix."""
    for width in range(min(len(stored), len(asked), 6), 3, -1):
        if stored[-width:] == asked[-width:]:
            return True
    return False


def _decision_option(value: str) -> tuple[str, str] | None:
    """Only compare an explicit option and facet, never arbitrary sentence meaning."""
    replacement = DECISION_REPLACEMENT.search(value)
    if replacement:
        return replacement.group(1), replacement.group(3).casefold()
    match = DECISION_OPTION.search(value)
    if not match:
        return None
    choice = re.sub(r"\s+", "", match.group(1)).casefold()
    return (match.group(2), choice) if choice else None


def _decision_group(scope: str, facet: str) -> tuple[str, str]:
    return (scope[8:][-6:], facet)


def explicitly_replaced_auto_ids(new_value: str, old_facts: list[dict]) -> tuple[str, ...]:
    """Return only auto facts named by an unambiguous from-X-to-Y statement."""
    replacement = DECISION_REPLACEMENT.search(new_value)
    new_scope = memory_scope(new_value)
    if not replacement or not new_scope.startswith("project:"):
        return ()
    facet, old_choice, new_choice = replacement.groups()
    old_choice, new_choice = old_choice.casefold(), new_choice.casefold()
    if old_choice == new_choice:
        return ()
    result = []
    for old in old_facts:
        if old.get("kind") != "project_decision" or old.get("origin") != "auto":
            continue
        old_scope = old.get("scope_key") or memory_scope(old.get("value", ""))
        option = _decision_option(old.get("value", ""))
        if (old_scope.startswith("project:")
                and _same_project_label(old_scope[8:], new_scope[8:])
                and option == (facet, old_choice) and old.get("id")):
            result.append(old["id"])
    return tuple(result)


def relevant_profile(facts: list[dict], question: str) -> dict[str, str]:
    """Keep stable global profile fields and only bounded, relevant scoped facts."""
    profile = {item["kind"]: item["value"] for item in facts
               if item["kind"] not in SCOPED_KINDS}
    question_projects = {match.group(1) for match in PROJECT_NAME.finditer(question)
                         if not any(match.group(1).endswith(generic)
                                    for generic in GENERIC_PROJECT_NAMES)}
    for kind in ("project_decision", "work_rule"):
        candidates = [item for item in facts if item["kind"] == kind]
        selected = []
        conflicts: set[str] = set()
        decision_groups: dict[tuple[str, str], set[str]] = {}
        if kind == "project_decision":
            for item in candidates:
                scope = item.get("scope_key") or memory_scope(item["value"])
                option = _decision_option(item["value"])
                if scope.startswith("project:") and option:
                    decision_groups.setdefault(_decision_group(scope, option[0]), set()).add(option[1])
        for item in sorted(candidates, key=lambda row: row.get("updated_at", ""), reverse=True):
            scope = item.get("scope_key") or memory_scope(item["value"])
            if scope.startswith("project:"):
                if not any(_same_project_label(scope[8:], name)
                           for name in question_projects):
                    continue
            elif kind == "project_decision":
                if question_projects:
                    continue
                if not any(term in question for term in ("项目", "评价", "协议", "研究方向",
                                                     "实验", "比较")):
                    continue
            else:
                if not any(term in question for term in ("实验", "比较", "工作", "分析", "步骤", "流程", "规则")):
                    continue
            if kind == "project_decision":
                option = _decision_option(item["value"])
                if (scope.startswith("project:") and option
                        and len(decision_groups.get(_decision_group(scope, option[0]), ())) > 1):
                    conflicts.add(f"{_decision_group(scope, option[0])[0]}的{option[0]}")
                    continue
            selected.append(item["value"])
            if len(selected) == 3:
                break
        if selected:
            profile[kind] = "；".join(selected)[:600]
        if conflicts:
            profile["_memory_conflicts"] = "；".join(sorted(conflicts)[:3])[:180]
    return profile
