"""Owner-scoped memory lifecycle projections; no model-generated rule is trusted here."""

import re

from app.api.memory_scope import DECISION_REPLACEMENT, memory_scope, relevant_profile
from app.api.memory_episodes import relevant_episodes


CAUSE = re.compile(r"(?:因为|由于|原因是)([^，,。；;!?！？]{2,40})")


def encode_memory(record: dict, owner_id: str) -> dict:
    """Encode an already validated fact without inventing missing provenance."""
    value = record["value"]
    replacement = DECISION_REPLACEMENT.search(value) if record["kind"] == "project_decision" else None
    return {
        "subject": owner_id,
        "kind": record["kind"],
        "topic": replacement.group(1) if replacement else record["kind"],
        "current_state": replacement.group(3) if replacement else value,
        "previous_state": replacement.group(2) if replacement else None,
        "change_type": "confirmed_replacement" if replacement else "user_stated",
        "scope_key": record.get("scope_key") or memory_scope(value),
        "source_conversation_id": record.get("source_conversation_id"),
        "source_conversation_ids": record.get("source_conversation_ids", []),
        "source_type": "user_statement" if record.get("origin") == "auto" else "manual_confirmation",
        "evidence_status": record.get("evidence_status") or (
            "user_stated" if record.get("origin") == "auto" else "manual_confirmed"),
        "updated_at": record["updated_at"],
        "lifecycle_state": record.get("lifecycle_state", "active"),
        "superseded_by": record.get("superseded_by"),
        "invalidated_at": record.get("invalidated_at"),
    }


def consolidate(facts: list[dict]) -> list[dict]:
    """Group only identical kind, scope and wording; preserve every source ID."""
    grouped: dict[tuple[str, str, str], dict] = {}
    for fact in facts:
        value = fact["value"].strip()
        scope = fact.get("scope_key") or memory_scope(value)
        key = (fact["kind"], scope, value.casefold())
        if key not in grouped:
            grouped[key] = {"kind": fact["kind"], "scope_key": scope,
                            "value": value, "source_conversation_ids": []}
        source_ids = fact.get("source_conversation_ids") or [fact.get("source_conversation_id")]
        for source in source_ids:
            if source and source not in grouped[key]["source_conversation_ids"]:
                grouped[key]["source_conversation_ids"].append(source)
    return list(grouped.values())


def reflection_candidates(episodes: list[dict]) -> list[dict]:
    """Two independent, matching causes yield a pending hypothesis, never an active rule."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for episode in episodes:
        scope = episode.get("scope_key") or memory_scope(episode["value"])
        match = CAUSE.search(episode["value"])
        if not scope.startswith("project:") or not match:
            continue
        cause = re.sub(r"\s+", "", match.group(1)).casefold()
        grouped.setdefault((scope, cause), []).append(episode)
    result = []
    for (scope, cause), items in grouped.items():
        sources = sorted({item["source_conversation_id"] for item in items})
        if len(sources) >= 2:
            result.append({"scope_key": scope, "cause": cause,
                           "source_conversation_ids": sources,
                           "status": "pending_validation"})
    return result


def retrieve_for_question(facts: list[dict], episodes: list[dict], question: str) -> dict:
    """The same bounded selection used by chat; retrieval is distinct from storage."""
    profile = relevant_profile(facts, question)
    selected_episodes = relevant_episodes(episodes, question)
    if selected_episodes:
        profile["_user_reported_episodes"] = selected_episodes
    return profile
