"""Fixed retrieval/use cases for persisted, source-backed project memories."""

import unittest

from app.api.memory_lifecycle import retrieve_for_question
from app.api.user_memories import UserMemoryRepository
from app.security.policy import Classification, Subject


OWNER = Subject("alice", "org-a", frozenset(), Classification.INTERNAL)


class MemoryRetrievalScenarioTests(unittest.TestCase):
    def setUp(self):
        self.memory = UserMemoryRepository(":memory:", default_auto_suggest=True)

    def tearDown(self):
        self.memory.close()

    def profile(self, question):
        return retrieve_for_question(self.memory.list_for(OWNER), [], question)

    def test_project_aliases_unrelated_question_and_source_lifecycle(self):
        value = "华东门店巡检项目采用 B 协议"
        for source in ("conversation-one", "conversation-two"):
            self.assertIsNotNone(self.memory.upsert_auto(
                OWNER, "project_decision", value, source, "我已经决定" + value))
        questions = (
            "华东门店巡检项目目前采用什么协议？",
            "门店巡检项目的协议定下来了吗？",
            "请说说巡检项目的协议。",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertIn(value, self.profile(question).get("project_decision", ""))
        self.assertNotIn("project_decision", self.profile("介绍一下年假制度"))
        self.memory.discard_conversation_suggestions(OWNER, "conversation-one")
        self.assertIn(value, self.profile(questions[1]).get("project_decision", ""))
        self.assertEqual(self.memory.list_for(OWNER)[0]["source_conversation_ids"],
                         ["conversation-two"])
        self.memory.discard_conversation_suggestions(OWNER, "conversation-two")
        self.assertNotIn("project_decision", self.profile(questions[1]))

    def test_conflicting_decisions_are_not_used_as_a_single_answer(self):
        for source, value in (("first", "门店巡检项目采用 A 协议"),
                              ("second", "门店巡检项目采用 B 协议")):
            self.assertIsNotNone(self.memory.upsert_auto(
                OWNER, "project_decision", value, source, "我已经决定" + value))
        profile = self.profile("门店巡检项目现在采用哪个协议？")
        self.assertNotIn("project_decision", profile)
        self.assertIn("协议", profile.get("_memory_conflicts", ""))
