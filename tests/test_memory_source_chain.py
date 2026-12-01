import unittest

from app.api.memory_read_barrier import list_memories_with_source_barrier
from app.api.memory_source_chain import add_source, remove_source, sources
from app.security.policy import Classification, Subject


class MemorySourceChainTests(unittest.TestCase):
    def test_source_helpers_deduplicate_and_remove_one_source(self):
        self.assertEqual(sources('["first", "first"]'), ("first",))
        self.assertEqual(add_source('["first"]', "second"), ("first", "second"))
        self.assertEqual(remove_source(("first", "second"), "second"), ("first",))

    def test_read_barrier_uses_any_live_source_without_exposing_deleted_source(self):
        subject = Subject("alice", "org-a", frozenset(), Classification.INTERNAL)

        class Memories:
            def list_for(self, owner):
                self_owner = owner
                assert self_owner == subject
                return [{"kind": "answer_preference", "value": "简短回答",
                         "origin": "auto", "source_conversation_id": "deleted",
                         "source_conversation_ids": ["live", "deleted"]}]

        class Conversations:
            def owned_source_ids(self, owner, source_ids):
                assert owner == subject
                assert source_ids == {"live", "deleted"}
                return {"live"}

        visible = list_memories_with_source_barrier(subject, Memories(), Conversations())
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0]["source_conversation_id"], "live")
        self.assertEqual(visible[0]["source_conversation_ids"], ["live"])
