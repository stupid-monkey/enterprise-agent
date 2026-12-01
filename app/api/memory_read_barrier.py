"""Source liveness adapter for deployments with SQLite-owned conversations."""

from app.api.conversations import ConversationRepository
from app.api.pg_user_memories import PgUserMemoryRepository
from app.security.policy import Subject


def list_memories_with_source_barrier(subject: Subject,
                                      memories: PgUserMemoryRepository,
                                      conversations: ConversationRepository) -> list[dict]:
    """Hide auto facts whose owner-scoped source no longer exists in SQLite.

    A deletion committed before the SQLite liveness read cannot expose its
    stale PostgreSQL fact, even when the delete relay has not run yet. A source
    read failure propagates; callers must not fall back to the raw PG result.
    """
    facts = memories.list_for(subject)
    source_ids = {source for fact in facts if fact["origin"] == "auto"
                  for source in fact.get("source_conversation_ids",
                                         [fact.get("source_conversation_id")]) if source}
    live = conversations.owned_source_ids(subject, source_ids)
    visible = []
    for fact in facts:
        if fact["origin"] != "auto":
            visible.append(fact)
            continue
        current = [source for source in fact.get("source_conversation_ids",
                   [fact.get("source_conversation_id")]) if source in live]
        if current:
            visible.append({**fact, "source_conversation_id": current[-1],
                            "source_conversation_ids": current})
    return visible
