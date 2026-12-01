import os
import tempfile
import time
import unittest
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql

from app.api.memory_episodes import durable_episode_candidate, relevant_episodes
from app.api.memory_suggestions import MemoryAnalysis
from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.main import create_app
from fastapi.testclient import TestClient
from app.api.pg_user_memories import PgUserMemoryRepository
from app.api.postgres_memory_service import PostgresMemoryService
from app.api.user_memories import UserMemoryRepository
from app.security.policy import Classification, Subject


ALICE = Subject("alice", "org-a", frozenset(), Classification.INTERNAL)
BOB = Subject("bob", "org-a", frozenset(), Classification.INTERNAL)
EVENT = "上周我负责的门店巡检项目部署失败，因为配置写错，已经修复"


class EpisodeRulesTests(unittest.TestCase):
    def test_event_needs_own_past_outcome_and_context(self):
        self.assertTrue(durable_episode_candidate(EVENT, EVENT))
        for text in ("今天天气不错", "我正在考虑门店巡检项目部署",
                     "上周同事的门店巡检项目部署失败，因为配置写错",
                     "上周我负责的门店巡检项目部署失败，以后必须检查配置",
                     "帮我临时生成一份 PPT"):
            self.assertFalse(durable_episode_candidate(text, text), text)
        self.assertFalse(durable_episode_candidate(EVENT, "资料中说：" + EVENT))

    def test_relevance_does_not_bleed_across_projects(self):
        item = {"value": EVENT, "scope_key": "project:门店巡检项目", "created_at": "2026-01-01"}
        self.assertEqual(relevant_episodes([item], "财务改造项目怎么部署？"), [])
        self.assertEqual(relevant_episodes([item], "门店巡检项目上次为何失败？"), [EVENT])

    def test_postgres_read_barrier_hides_unrelayed_deleted_source(self):
        class Repository:
            def list_episodes_for(self, subject):
                return [{"source_conversation_id": "deleted", "value": EVENT}]

        class Conversations:
            def owned_source_ids(self, subject, sources):
                self.sources = sources
                return set()

        service = PostgresMemoryService.__new__(PostgresMemoryService)
        service.conversations = Conversations()
        service._repository = lambda: Repository()
        self.assertEqual(service.list_episodes_for(ALICE), [])
        self.assertEqual(service.conversations.sources, {"deleted"})


class SqliteEpisodeTests(unittest.TestCase):
    def test_owner_lease_delete_and_source_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = UserMemoryRepository(Path(directory) / "memory.db", default_auto_suggest=True)
            try:
                self.assertTrue(repo.enqueue_suggestion(ALICE, EVENT, "source-1", include_ordinary=True))
                job = repo.claim_suggestion_job()
                lease = (job["id"], job["lease_token"])
                self.assertIsNone(repo.upsert_episode_auto(BOB, EVENT, "source-1", EVENT, job_lease=lease))
                self.assertIsNone(repo.upsert_episode_auto(ALICE, EVENT, "source-2", EVENT, job_lease=lease))
                self.assertIsNone(repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT,
                                                            job_lease=(job["id"], "wrong")))
                item = repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT, job_lease=lease)
                self.assertIsNotNone(item)
                self.assertEqual(repo.list_episodes_for(BOB), [])
                self.assertTrue(repo.delete_episode(ALICE, item["id"]))
                self.assertIsNone(repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT,
                                                            job_lease=lease))
                self.assertEqual(repo.list_episodes_for(ALICE), [])
            finally:
                repo.close()

    def test_source_deletion_removes_event(self):
        repo = UserMemoryRepository(":memory:", default_auto_suggest=True)
        try:
            repo.enqueue_suggestion(ALICE, EVENT, "source-1", include_ordinary=True)
            job = repo.claim_suggestion_job()
            self.assertIsNotNone(repo.upsert_episode_auto(
                ALICE, EVENT, "source-1", EVENT, job_lease=(job["id"], job["lease_token"])))
            repo.discard_conversation_suggestions(ALICE, "source-1")
            self.assertEqual(repo.list_episodes_for(ALICE), [])
        finally:
            repo.close()


class EpisodeApiTests(unittest.TestCase):
    def test_automatic_event_is_personal_and_deleted_with_source(self):
        class Suggester:
            def analyze(self, question, context=()):
                return MemoryAnalysis((), (), (EVENT,))

        class Responder:
            def __init__(self):
                self.calls = []

            def stream(self, question, history, profile):
                self.calls.append((question, profile))
                yield "收到。"

        auth = LocalAuth([LocalAccount("alice", hash_password("password"), ALICE),
                          LocalAccount("bob", hash_password("password"), BOB)])
        responder = Responder()
        client = TestClient(create_app(auth=auth, general_responder=responder,
                                       memory_suggester=Suggester(), auto_memory=True))
        def headers(name):
            token = client.post("/api/v1/auth/login", json={
                "username": name, "password": "password"}).json()["access_token"]
            return {"Authorization": "Bearer " + token}
        alice, bob = headers("alice"), headers("bob")
        response = client.post("/api/v1/conversations/answers/stream", headers=alice,
                               json={"question": EVENT})
        self.assertEqual(response.status_code, 200)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not client.get(
                "/api/v1/me/memory-episodes", headers=alice).json():
            time.sleep(0.02)
        listed = client.get("/api/v1/me/memory-episodes", headers=alice)
        self.assertEqual(listed.headers["cache-control"], "no-store")
        self.assertEqual(len(listed.json()), 1)
        item = listed.json()[0]
        client.post("/api/v1/conversations/answers/stream", headers=alice,
                    json={"question": "门店巡检项目上次怎么处理？"})
        self.assertEqual(responder.calls[-1][1]["_user_reported_episodes"], [EVENT])
        client.post("/api/v1/conversations/answers/stream", headers=alice,
                    json={"question": "财务改造项目上次怎么处理？"})
        self.assertNotIn("_user_reported_episodes", responder.calls[-1][1])
        self.assertEqual(client.get("/api/v1/me/memory-episodes", headers=bob).json(), [])
        self.assertEqual(client.delete("/api/v1/me/memory-episodes/" + item["id"],
                                       headers=bob).status_code, 404)
        self.assertEqual(client.delete("/api/v1/conversations/" + item["source_conversation_id"],
                                       headers=alice).status_code, 204)
        self.assertEqual(client.get("/api/v1/me/memory-episodes", headers=alice).json(), [])


@unittest.skipUnless(os.getenv("MEMORY_TEST_DATABASE_URL"), "requires isolated PostgreSQL lab")
class PostgresEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.dsn = os.environ["MEMORY_TEST_DATABASE_URL"]
        self.schema = "episode_test_" + uuid4().hex[:12]
        self.repo = PgUserMemoryRepository(self.dsn, schema=self.schema)
        self.repo.create_schema()
        self.repo.set_auto_suggest(ALICE, True)

    def tearDown(self):
        self.repo.close()
        with psycopg.connect(self.dsn, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))

    def test_lease_owner_and_deleted_source(self):
        self.repo.register_source(ALICE, "source-1")
        self.assertIsNotNone(self.repo.enqueue_suggestion(ALICE, EVENT, "source-1"))
        job = self.repo.claim_suggestion_job()
        lease = (job["id"], job["lease_token"])
        self.assertIsNone(self.repo.upsert_episode_auto(BOB, EVENT, "source-1", EVENT, job_lease=lease))
        item = self.repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT, job_lease=lease)
        self.assertIsNotNone(item)
        self.assertEqual(self.repo.list_episodes_for(BOB), [])
        self.assertTrue(self.repo.delete_source(ALICE, "source-1"))
        self.assertEqual(self.repo.list_episodes_for(ALICE), [])
        self.assertIsNone(self.repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT,
                                                         job_lease=lease))

    def test_delete_suppresses_rewrite(self):
        self.repo.register_source(ALICE, "source-1")
        self.repo.enqueue_suggestion(ALICE, EVENT, "source-1")
        job = self.repo.claim_suggestion_job()
        lease = (job["id"], job["lease_token"])
        item = self.repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT, job_lease=lease)
        self.assertTrue(self.repo.delete_episode(ALICE, item["id"]))
        self.assertIsNone(self.repo.upsert_episode_auto(ALICE, EVENT, "source-1", EVENT,
                                                         job_lease=lease))
        self.assertEqual(self.repo.list_episodes_for(ALICE), [])

    def test_v8_to_v9_migration_is_idempotent(self):
        with self.repo.connection.transaction():
            self.repo.connection.execute("DROP TABLE memory_episode")
            self.repo.connection.execute("""ALTER TABLE memory_queue_schema_version
                DROP CONSTRAINT memory_queue_schema_version_version_check""")
            self.repo.connection.execute("UPDATE memory_queue_schema_version SET version = 8")
            self.repo.connection.execute("""ALTER TABLE memory_queue_schema_version
                ADD CONSTRAINT memory_queue_schema_version_version_check CHECK (version = 8)""")
        self.repo.create_schema()
        self.repo.create_schema()
        self.assertEqual(self.repo.connection.execute(
            "SELECT version FROM memory_queue_schema_version").fetchone()["version"], 11)
        self.assertEqual(self.repo.list_episodes_for(ALICE), [])


if __name__ == "__main__":
    unittest.main()
