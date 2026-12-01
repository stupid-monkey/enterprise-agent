"""Check write, retrieval and answer use as distinct observable stages."""

import time
import unittest

from fastapi.testclient import TestClient

from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.main import create_app
from app.api.memory_suggestions import MemoryAnalysis
from app.api.user_memories import UserMemoryRepository
from app.security.policy import Classification, Subject


PREFERENCE = "以后讲课不要提供代码"
QUESTION = "解释一下代理工作流的原理"


class FixedMemorySuggester:
    def analyze(self, question, context=()):
        memories = (("answer_preference", PREFERENCE),) if question == PREFERENCE else ()
        return MemoryAnalysis(memories, ())


class PreferenceAwareResponder:
    def __init__(self):
        self.calls = []

    def stream(self, question, history, profile):
        self.calls.append((question, dict(profile)))
        yield ("纯理论说明：代理先判断目标，再调用工具。"
               if PREFERENCE in profile.get("answer_preference", "")
               else "示例代码：run_agent()")


class MemoryLifecycleJourneyTests(unittest.TestCase):
    def test_cross_conversation_write_retrieve_use_and_source_forget(self):
        alice = Subject("alice", "org-a", frozenset(), Classification.INTERNAL)
        bob = Subject("bob", "org-a", frozenset(), Classification.INTERNAL)
        auth = LocalAuth([
            LocalAccount("alice", hash_password("password"), alice),
            LocalAccount("bob", hash_password("password"), bob),
        ])
        memories = UserMemoryRepository(":memory:", default_auto_suggest=True)
        responder = PreferenceAwareResponder()
        app = create_app(auth=auth, memories=memories, general_responder=responder,
                         memory_suggester=FixedMemorySuggester(), auto_memory=True)
        try:
            with TestClient(app) as client:
                def headers(username):
                    token = client.post("/api/v1/auth/login", json={
                        "username": username, "password": "password",
                    }).json()["access_token"]
                    return {"Authorization": f"Bearer {token}"}

                alice_headers, bob_headers = headers("alice"), headers("bob")
                first = client.post("/api/v1/conversations/answers/stream",
                                    headers=alice_headers, json={"question": PREFERENCE})
                self.assertIn('"type": "done"', first.text)
                deadline = time.monotonic() + 3
                while not memories.list_for(alice) and time.monotonic() < deadline:
                    time.sleep(0.01)
                stored = memories.list_for(alice)
                self.assertEqual(len(stored), 1, "write stage")
                self.assertEqual(stored[0]["value"], PREFERENCE)
                source_id = stored[0]["source_conversation_id"]

                second = client.post("/api/v1/conversations/answers/stream",
                                     headers=alice_headers, json={"question": QUESTION})
                self.assertIn("纯理论说明", second.text, "answer utilization stage")
                self.assertEqual(responder.calls[-1][1]["answer_preference"],
                                 PREFERENCE, "retrieval stage")
                other = client.post("/api/v1/conversations/answers/stream",
                                    headers=bob_headers, json={"question": QUESTION})
                self.assertIn("示例代码", other.text)
                self.assertEqual(client.delete("/api/v1/conversations/" + source_id,
                                               headers=alice_headers).status_code, 204)
                self.assertEqual(memories.list_for(alice), [], "source forget stage")
                after_delete = client.post("/api/v1/conversations/answers/stream",
                                           headers=alice_headers, json={"question": QUESTION})
                self.assertIn("示例代码", after_delete.text)
        finally:
            memories.close()
