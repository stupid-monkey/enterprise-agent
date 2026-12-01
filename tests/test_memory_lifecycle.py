import unittest

from app.api.memory_lifecycle import (consolidate, encode_memory,
                                      reflection_candidates, retrieve_for_question)
from app.api.user_memories import UserMemoryRepository
from app.security.policy import Classification, Subject


class MemoryLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.owner = Subject("alice", "org-a", frozenset(), Classification.INTERNAL)
        self.other = Subject("alice", "org-b", frozenset(), Classification.INTERNAL)
        self.repo = UserMemoryRepository(":memory:", default_auto_suggest=True)

    def tearDown(self):
        self.repo.close()

    def test_encode_retrieve_supersede_and_physical_source_delete(self):
        old = "门店巡检项目采用 A 协议"
        changed = "我已经决定把门店巡检项目的协议从 A 改为 B"
        first = self.repo.upsert_auto(self.owner, "project_decision", old,
                                      "source-old", "我已经决定" + old)
        second = self.repo.upsert_auto(self.owner, "project_decision", changed,
                                       "source-new", changed)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        active = self.repo.list_for(self.owner)
        self.assertEqual([item["id"] for item in active], [second["id"]])
        encoded = encode_memory(active[0], self.owner.user_id)
        self.assertEqual((encoded["topic"], encoded["previous_state"],
                          encoded["current_state"], encoded["change_type"]),
                         ("协议", "A", "B", "confirmed_replacement"))
        self.assertEqual(encoded["scope_key"], "project:门店巡检项目")
        self.assertIn("改为 B", retrieve_for_question(active, [],
                          "门店巡检项目目前采用什么协议？")["project_decision"])
        history = self.repo.list_superseded_for(self.owner)
        self.assertEqual(history[0]["id"], first["id"])
        self.assertEqual(history[0]["superseded_by"], second["id"])
        self.assertEqual(self.repo.list_for(self.other), [])
        self.assertEqual(self.repo.list_superseded_for(self.other), [])
        self.repo.discard_conversation_suggestions(self.owner, "source-old")
        self.assertEqual(self.repo.list_superseded_for(self.owner), [])
        self.repo.discard_conversation_suggestions(self.owner, "source-new")
        self.assertEqual(self.repo.list_for(self.owner), [])

    def test_consolidation_keeps_scope_and_provenance(self):
        facts = [
            {"kind": "answer_preference", "value": "以后讲课不要代码",
             "scope_key": "general", "source_conversation_id": "one"},
            {"kind": "answer_preference", "value": "以后讲课不要代码",
             "scope_key": "general", "source_conversation_id": "two"},
            {"kind": "answer_preference", "value": "以后讲课不要代码",
             "scope_key": "project:研究项目", "source_conversation_id": "three"},
        ]
        grouped = consolidate(facts)
        self.assertEqual(len(grouped), 2)
        self.assertEqual(grouped[0]["source_conversation_ids"], ["one", "two"])
        self.assertEqual(grouped[1]["source_conversation_ids"], ["three"])

    def test_reflection_requires_two_independent_matching_sources(self):
        episode = {"scope_key": "project:巡检项目", "value":
                   "上次我们巡检项目测试失败，因为标签映射错误，后来修复了",
                   "source_conversation_id": "one"}
        self.assertEqual(reflection_candidates([episode]), [])
        self.assertEqual(reflection_candidates([episode, episode]), [])
        another = {**episode, "source_conversation_id": "two"}
        candidates = reflection_candidates([episode, another])
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["status"], "pending_validation")
        self.assertEqual(candidates[0]["source_conversation_ids"], ["one", "two"])

    def test_duplicate_fact_keeps_other_source_until_last_source_is_deleted(self):
        examples = (("answer_preference", "以后讲课不要提供代码"),
                    ("project_decision", "门店巡检项目采用 A 协议"))
        for kind, value in examples:
            text = value if kind == "answer_preference" else "我已经决定" + value
            self.assertIsNotNone(self.repo.upsert_auto(self.owner, kind, value,
                                                       "source-one", text))
            self.assertIsNotNone(self.repo.upsert_auto(self.owner, kind, value,
                                                       "source-two", text))
        by_kind = {row["kind"]: row for row in self.repo.list_for(self.owner)}
        self.assertEqual(set(by_kind), {"answer_preference", "project_decision"})
        for fact in by_kind.values():
            self.assertEqual(fact["source_conversation_ids"], ["source-one", "source-two"])
        self.repo.discard_conversation_suggestions(self.owner, "source-two")
        for fact in self.repo.list_for(self.owner):
            self.assertEqual(fact["source_conversation_id"], "source-one")
            self.assertEqual(fact["source_conversation_ids"], ["source-one"])
        self.assertEqual(self.repo.list_for(self.other), [])
        self.repo.discard_conversation_suggestions(self.owner, "source-one")
        self.assertEqual(self.repo.list_for(self.owner), [])
