"""Lifecycle and leased-job execution for automatic user memory extraction."""

import logging
import os
import threading
from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                    AuthenticationError, RateLimitError)

from app.api.memory_episodes import durable_episode_candidate
from app.api.memory_suggestions import (OpenAIMemorySuggester,
                                        durable_memory_candidate,
                                        eligible_auto_memory_text,
                                        eligible_user_text)
from app.api.user_memories import MEMORY_KINDS
from app.security.policy import Classification, Subject


logger = logging.getLogger(__name__)


def memory_failure_code(error: Exception) -> tuple[str, bool]:
    """Classify worker failures without logging model input or error messages."""
    if isinstance(error, (APITimeoutError, TimeoutError)):
        return "model_timeout", True
    if isinstance(error, RateLimitError):
        return "model_rate_limited", True
    if isinstance(error, (APIConnectionError, ConnectionError)):
        return "model_unavailable", True
    if isinstance(error, AuthenticationError):
        return "model_auth_failed", False
    if isinstance(error, APIStatusError):
        return ("model_unavailable", True) if error.status_code >= 500 else ("model_invalid", False)
    if isinstance(error, (ValueError, TypeError)):
        return "model_invalid", False
    return "memory_write_failed", False


class MemorySuggestionWorker:
    def __init__(self, app, failure_code):
        self.app = app
        self.failure_code = failure_code
        self.lock = threading.Lock()
        self.running = False
        self.stop_event = threading.Event()
        self.thread = None

    def reset_stop(self) -> None:
        self.stop_event.clear()

    def stop(self) -> None:
        self.stop_event.set()

    def join(self, timeout: float = 5.0) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def suggest_after_answer(self, subject: Subject, question: str, conversation_id: str,
                             context: tuple[str, ...] = (),
                             job_lease: tuple[str, str] | None = None) -> None:
        repository = self.app.state.memories
        if (not self.app.state.conversations.owns(subject, conversation_id)
                or not repository.auto_suggest_enabled(subject)
                or not (eligible_auto_memory_text(question) if self.app.state.auto_memory_enabled
                        else eligible_user_text(question))):
            return
        try:
            suggester = self.app.state.memory_suggester
            if suggester is None:
                from app.llm.client import create_llm_client

                suggester = OpenAIMemorySuggester(
                    create_llm_client(timeout=25.0, max_retries=0),
                    os.getenv("GENERAL_OPENAI_MODEL", "gpt-4.1-mini"),
                    os.getenv("GENERAL_API_STYLE", "responses"))
            analyze = getattr(suggester, "analyze", None)
            prior_auto = {memory["kind"]: memory for memory in repository.list_for(subject)
                          if memory["kind"] in ("role", "task") and memory["origin"] == "auto"
                          and memory["source_conversation_id"] != conversation_id}
            if self.app.state.auto_memory_enabled and callable(analyze):
                if isinstance(suggester, OpenAIMemorySuggester) and prior_auto:
                    analysis = analyze(question, context,
                                       existing_auto=tuple((kind, memory["value"])
                                                           for kind, memory in prior_auto.items()))
                else:
                    analysis = analyze(question, context)
                candidates, retractions = analysis.memories, analysis.forget
                episodes = getattr(analysis, "episodes", ())
            else:
                candidates, retractions = suggester.suggest(question, context), ()
                episodes = ()
            if job_lease and not repository.job_lease_current(*job_lease):
                return
            for kind, evidence in retractions:
                if (kind in MEMORY_KINDS and isinstance(evidence, str) and evidence in question
                        and not any(candidate_kind == kind for candidate_kind, _ in candidates)
                        and self.app.state.conversations.owns(subject, conversation_id)):
                    if isinstance(suggester, OpenAIMemorySuggester) and kind in prior_auto:
                        if kind == "task" and repository.forget_auto_task_cross_session(
                                subject, prior_auto[kind], conversation_id, question, evidence,
                                job_lease=job_lease):
                            continue
                        if kind == "role" and repository.forget_auto_role_cross_session(
                                subject, prior_auto[kind], conversation_id, question, evidence,
                                job_lease=job_lease):
                            continue
                    repository.forget_auto_from_context(subject, kind, conversation_id, context,
                                                        job_lease=job_lease)
            for kind, value in candidates:
                # A test double must pass the same validation as model output.
                if (kind in MEMORY_KINDS and isinstance(value, str)
                        and durable_memory_candidate(kind, value, question)
                        and self.app.state.conversations.owns(subject, conversation_id)):
                    if self.app.state.auto_memory_enabled:
                        repository.upsert_auto(subject, kind, value, conversation_id, question,
                                               job_lease=job_lease)
                        # The conversation and memory tables use separate SQLite files.
                        # Close the gap if deletion won between the ownership check and write.
                        if not self.app.state.conversations.owns(subject, conversation_id):
                            repository.discard_conversation_suggestions(subject, conversation_id)
                    else:
                        repository.propose(subject, kind, value, conversation_id, question,
                                           job_lease=job_lease)
            if self.app.state.auto_memory_enabled:
                for value in episodes[:1]:
                    if (durable_episode_candidate(value, question)
                            and self.app.state.conversations.owns(subject, conversation_id)):
                        repository.upsert_episode_auto(subject, value, conversation_id, question,
                                                       job_lease=job_lease)
                        if not self.app.state.conversations.owns(subject, conversation_id):
                            repository.discard_conversation_suggestions(subject, conversation_id)
        except Exception:
            # This runs only in the background worker; let it record and retry failures.
            raise

    def start(self) -> None:
        if self.app.state.memory_suggester is None and not os.getenv("OPENAI_API_KEY", "").strip():
            # Keep pending jobs for the next configured API start, up to their 24-hour limit.
            return
        with self.lock:
            if self.running:
                return
            self.running = True

        def run() -> None:
            while not self.stop_event.is_set():
                with self.lock:
                    try:
                        job = self.app.state.memories.claim_suggestion_job()
                    except Exception:
                        if self.app.state.postgres_memory_enabled:
                            self.stop_event.wait(2)
                            continue
                        self.running = False
                        return
                    if job is None:
                        try:
                            lease_delay = self.app.state.memories.next_suggestion_lease_delay()
                        except Exception:
                            if self.app.state.postgres_memory_enabled:
                                self.stop_event.wait(2)
                                continue
                            self.running = False
                            return
                        if lease_delay is None:
                            if self.app.state.postgres_memory_enabled:
                                self.stop_event.wait(1)
                                continue
                            self.running = False
                            return
                if job is None:
                    self.stop_event.wait(min(2.0, max(0.1, lease_delay)))
                    continue
                try:
                    owner = Subject(job["owner_id"], job["org_id"], frozenset(), Classification.INTERNAL)
                    self.suggest_after_answer(owner, job["question"], job["source_conversation_id"],
                                              job["context"], (job["id"], job["lease_token"]))
                except Exception as error:
                    reason_code, retryable = self.failure_code(error)
                    logger.warning("Memory extraction failed reason_code=%s", reason_code)
                    try:
                        self.app.state.memories.fail_suggestion_job(job["id"], job["lease_token"],
                                                                    reason_code, retryable=retryable)
                    except Exception:
                        if self.app.state.postgres_memory_enabled:
                            self.stop_event.wait(2)
                            continue
                        with self.lock:
                            self.running = False
                        return
                else:
                    try:
                        self.app.state.memories.finish_suggestion_job(job["id"], job["lease_token"])
                    except Exception:
                        if self.app.state.postgres_memory_enabled:
                            self.stop_event.wait(2)
                            continue
                        with self.lock:
                            self.running = False
                        return
            with self.lock:
                self.running = False

        self.thread = threading.Thread(target=run, daemon=True, name="memory-suggestion")
        self.thread.start()

    def schedule(self, subject: Subject, question: str, conversation_id: str,
                 detail: dict | None) -> None:
        context = tuple(turn["question"] for turn in (detail["turns"] if detail else [])
                        if turn["mode"] == "general" and eligible_auto_memory_text(turn["question"]))[-3:]
        if self.app.state.memories.enqueue_suggestion(subject, question, conversation_id,
                                                      include_ordinary=self.app.state.auto_memory_enabled,
                                                      context=context):
            self.start()
