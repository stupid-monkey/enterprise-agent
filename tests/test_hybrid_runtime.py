"""Hybrid fallback must never turn an unverified shadow hit into evidence."""

import unittest

from fastapi.testclient import TestClient

from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.documents import DocumentRepository
from app.api.gpt_answers import QuoteChoice, QuoteSelection
from app.api.hybrid_runtime import supported_hybrid_quotes
from app.api.main import create_app
from app.security.policy import Classification, Subject


QUESTION = "五年工龄休息多久"


class CandidateClient:
    def __init__(self, candidate):
        self.candidate = candidate
        self.calls = 0

    def search(self, subject, question, area):
        self.calls += 1
        return [self.candidate]


class Selector:
    def __init__(self, quote):
        self.quote = quote

    def select(self, question, evidence):
        return QuoteSelection(quotes=[QuoteChoice(evidence_index=0, quote=self.quote)])


class HybridRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.subject = Subject("employee-001", "demo-org", frozenset({"general"}),
                               Classification.INTERNAL)
        self.docs = DocumentRepository(":memory:", seed_demo=True)
        row = self.docs._db.execute("""SELECT s.segment_id, s.text, d.document_id, d.version
            FROM document_segments s JOIN documents d USING(document_id)
            WHERE d.document_id = '2'""").fetchone()
        self.candidate = {"segment_id": row["segment_id"], "document_id": row["document_id"],
                          "version": row["version"], "body": row["text"],
                          "vector_distance": 0.1}
        self.quote = "工作满 5 年的员工每年享受 10 天年假。"

    def tearDown(self):
        self.docs.close()

    def test_lexical_miss_becomes_cited_answer(self):
        self.assertFalse(self.docs.search_visible(self.subject, QUESTION))
        app = create_app(LocalAuth([LocalAccount("alice", hash_password("password"),
                                                self.subject)]), documents=self.docs,
                         quote_selector=Selector(self.quote))
        app.state.hybrid_client = CandidateClient(self.candidate)
        client = TestClient(app)
        token = client.post("/api/v1/auth/login", json={"username": "alice",
                                                        "password": "password"}).json()["access_token"]
        response = client.post("/api/v1/answers/workflow", json={"question": QUESTION},
                               headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "evidence_ready")
        self.assertEqual(response.json()["citations"][0]["document_id"], "2")

    def test_revoke_and_area_scope_fail_closed(self):
        provider = CandidateClient(self.candidate)
        self.docs.set_denied("demo-org", "2", self.subject.user_id, True)
        self.assertEqual(supported_hybrid_quotes(self.docs, self.subject, QUESTION, None,
                                                 provider, Selector(self.quote)), [])
        self.docs.set_denied("demo-org", "2", self.subject.user_id, False)
        self.assertEqual(supported_hybrid_quotes(self.docs, self.subject, QUESTION, "产品资料",
                                                 provider, Selector(self.quote)), [])

    def test_model_quote_must_be_verbatim_and_current(self):
        provider = CandidateClient(self.candidate)
        self.assertEqual(supported_hybrid_quotes(self.docs, self.subject, QUESTION, None,
                                                 provider, Selector("每年享受 20 天年假。")), [])
        self.assertEqual(supported_hybrid_quotes(
            self.docs, self.subject, QUESTION, None, provider, Selector(self.quote),
            before_return=lambda: self.docs.set_denied(
                "demo-org", "2", self.subject.user_id, True)), [])

    def test_stale_version_and_remote_failure(self):
        stale = CandidateClient({**self.candidate, "version": "v0"})
        self.assertEqual(supported_hybrid_quotes(self.docs, self.subject, QUESTION, None,
                                                 stale, Selector(self.quote)), [])

        class BrokenClient:
            def search(self, *_args):
                raise TimeoutError()

        self.assertEqual(supported_hybrid_quotes(self.docs, self.subject, QUESTION, None,
                                                 BrokenClient(), Selector(self.quote)), [])


if __name__ == "__main__":
    unittest.main()
