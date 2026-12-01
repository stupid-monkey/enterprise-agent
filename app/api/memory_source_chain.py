"""Small, deterministic source chains for owner-scoped automatic facts."""

import json


def sources(raw: object, fallback: str | None = None) -> tuple[str, ...]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = []
    if not isinstance(raw, (list, tuple)):
        raw = []
    result = []
    for item in raw:
        if isinstance(item, str) and item and item not in result:
            result.append(item)
    if not result and fallback:
        result.append(fallback)
    return tuple(result)


def add_source(raw: object, source_id: str, fallback: str | None = None) -> tuple[str, ...]:
    current = sources(raw, fallback)
    return current if source_id in current else (*current, source_id)


def remove_source(raw: object, source_id: str, fallback: str | None = None) -> tuple[str, ...]:
    return tuple(item for item in sources(raw, fallback) if item != source_id)
