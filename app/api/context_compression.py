"""Bounded, extractive context for older ordinary conversation turns."""

from app.api.content import search_terms


def compress_general_turns(turns: list[dict], question: str, *,
                           max_chars: int = 1200, max_items: int = 8) -> str:
    """Keep relevant decisions and user context without inventing a summary fact."""
    if not turns or max_chars < 1 or max_items < 1:
        return ""
    terms = search_terms(question, question=True)
    ranked = []
    for index, turn in enumerate(turns):
        if turn.get("mode") != "general" or turn.get("answer", {}).get("status") != "general":
            continue
        user = turn.get("question", "").strip()[:180]
        if not user:
            continue
        overlap = len(terms & search_terms(user))
        explicit = any(marker in user for marker in (
            "我负责", "我是", "我希望", "以后", "记住", "决定", "改成", "优先", "不要", "需要"))
        score = overlap * 10 + (3 if explicit else 0)
        if score:
            ranked.append((score, index, user))
    # Reserve the budget for the newest relevant statements before restoring order.
    chosen = []
    remaining = max_chars
    for _, index, user in sorted(ranked, key=lambda item: (-item[0], -item[1])):
        line = f"用户：{user}"
        if len(line) > remaining:
            continue
        chosen.append((index, line))
        remaining -= len(line) + 1
        if len(chosen) == max_items or remaining <= 0:
            break
    return "\n".join(line for _, line in sorted(chosen))
