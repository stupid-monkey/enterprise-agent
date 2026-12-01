"""Conservative user-reported episodic memory, separate from durable facts."""

import hashlib
import re

from app.api.memory_scope import PROJECT_NAME, memory_scope


PAST_EVENT = re.compile(r"(?:上次|此前|之前|昨天|上周|本周|刚才|刚刚|曾经|已经|已于|当时)")
SELF_EVENT = re.compile(r"(?:我|我们).{0,80}(?:上次|此前|之前|昨天|上周|本周|刚才|刚刚|曾经|已经|已于|当时)|"
                        r"(?:上次|此前|之前|昨天|上周|本周|刚才|刚刚|曾经|已经|已于|当时).{0,80}(?:我|我们)")
EVENT_OUTCOME = re.compile(r"(?:实验|测试|任务|项目|部署|发布|迁移|会议|复盘).{0,120}"
                           r"(?:失败|完成|成功|中断|回滚|修复|通过|未通过)")
CAUSAL_DETAIL = re.compile(r"(?:因为|原因|导致|由于|修复|解决|回滚|纠正|调整)")
EXTERNAL_ATTRIBUTION = re.compile(r"(?:资料|文档|新闻|同事|别人|他说|她说|他们说).{0,12}(?:中说|写着|提到|表示|说)")
EPISODE_LIFETIME_DAYS = 90
MAX_EPISODES_PER_OWNER = 30


def episode_id(value: str) -> str:
    return hashlib.sha256(value.strip().casefold().encode()).hexdigest()[:32]


def durable_episode_candidate(value: str, source_text: str) -> bool:
    """Require a quoted past event with an outcome and reusable context."""
    from app.api.memory_suggestions import eligible_auto_memory_text

    if (not isinstance(value, str) or not isinstance(source_text, str)
            or not 1 <= len(value.strip()) <= 200 or value not in source_text
            or not eligible_auto_memory_text(source_text)
            or EXTERNAL_ATTRIBUTION.search(source_text)
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or "?" in value or "？" in value):
        return False
    scope = memory_scope(value)
    return bool(PAST_EVENT.search(value) and SELF_EVENT.search(value)
                and not re.search(r"(?:以后|今后|下次|必须|应该|应当)", value)
                and EVENT_OUTCOME.search(value)
                and (scope.startswith("project:") or CAUSAL_DETAIL.search(value)))


def validated_episodes(raw: object, user_text: str) -> tuple[str, ...]:
    if not isinstance(raw, dict) or not isinstance(raw.get("episodes"), list):
        return ()
    result = []
    for item in raw["episodes"][:2]:
        value = item.get("value") if isinstance(item, dict) else None
        if durable_episode_candidate(value, user_text) and value not in result:
            result.append(value.strip())
    return tuple(result[:1])


def relevant_episodes(episodes: list[dict], question: str) -> list[str]:
    """Return at most two related, explicitly user-reported past events."""
    asked_projects = {match.group(1)[-6:] for match in PROJECT_NAME.finditer(question)}
    selected = []
    for episode in sorted(episodes, key=lambda row: row.get("created_at", ""), reverse=True):
        scope = episode.get("scope_key") or memory_scope(episode["value"])
        if scope.startswith("project:"):
            if not any(scope[8:].endswith(name) for name in asked_projects):
                continue
        elif not any(term in question and term in episode["value"]
                     for term in ("实验", "测试", "部署", "发布", "迁移", "会议", "复盘")):
            continue
        selected.append(episode["value"][:200])
        if len(selected) == 2:
            break
    return selected
