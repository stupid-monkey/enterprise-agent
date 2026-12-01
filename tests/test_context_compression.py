import unittest

from fastapi.testclient import TestClient

from app.api.auth import LocalAccount, LocalAuth, hash_password
from app.api.context_compression import compress_general_turns
from app.api.documents import DocumentRepository
from app.api.main import create_app
from app.security.policy import Classification, Subject


class CapturingResponder:
    def __init__(self):
        self.calls = []

    def stream(self, question, history, profile):
        self.calls.append((question, history, profile))
        yield "已收到。"


class ContextCompressionTests(unittest.TestCase):
    def setUp(self):
        self.subject = Subject("employee-001", "demo-org", frozenset({"general"}),
                               Classification.INTERNAL)
        self.other = Subject("employee-002", "demo-org", frozenset({"general"}),
                             Classification.INTERNAL)
        self.documents = DocumentRepository(":memory:")
        self.responder = CapturingResponder()
        auth = LocalAuth([LocalAccount("employee", hash_password("password"), self.subject)])
        self.app = create_app(auth, self.documents, general_responder=self.responder)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.documents.close()

    def test_old_general_turns_are_summarized_and_recent_turns_remain_verbatim(self):
        repository = self.app.state.conversations
        answer = {"status": "general", "paragraphs": ["明白了"], "citations": []}
        conversation_id = repository.append(self.subject, None,
                                             "我负责数据库迁移", "general", answer)
        repository.append(self.subject, conversation_id, "企业内部资料", "extract",
                          {"status": "no_evidence", "paragraphs": ["内部秘密"], "citations": []})
        for number in range(8):
            repository.append(self.subject, conversation_id, f"普通话题 {number}", "general", answer)
        token = self.client.post("/api/v1/auth/login", json={"username": "employee",
                                                        "password": "password"}).json()["access_token"]
        response = self.client.post("/api/v1/conversations/answers", json={
            "question": "Python 如何使用？", "conversation_id": conversation_id},
            headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(response.status_code, 200)
        _, history, profile = self.responder.calls[-1]
        self.assertEqual(len(history), 6)
        self.assertEqual(history[0][0], "普通话题 2")
        self.assertIn("数据库迁移", profile["_conversation_summary"])
        self.assertNotIn("内部秘密", profile["_conversation_summary"])
        self.assertEqual(repository.general_context(self.other, conversation_id), [])

    def test_summary_is_bounded_and_extractive(self):
        turns = [{"mode": "general", "question": "我希望以后简短回答第 " + str(index),
                  "answer": {"status": "general", "paragraphs": ["好的 " + str(index)]}}
                 for index in range(40)]
        summary = compress_general_turns(turns, "怎么回答？")
        self.assertLessEqual(len(summary), 1200)
        self.assertIn("我希望以后", summary)
        self.assertNotIn("编造", summary)

    def test_corrections_keep_chronological_order_and_irrelevant_turns_drop(self):
        answer = {"status": "general", "paragraphs": ["收到"]}
        turns = [{"mode": "general", "question": text, "answer": answer} for text in (
            "我们决定先做旧版数据库迁移",
            "今天天气不错",
            "后来决定改成先做新版数据库迁移",
        )]
        summary = compress_general_turns(turns, "数据库迁移方案是什么")
        self.assertLess(summary.index("旧版"), summary.index("新版"))
        self.assertNotIn("天气", summary)

    def test_new_correction_survives_budget_and_old_assistant_claim_is_excluded(self):
        turns = [
            {"mode": "general", "question": "项目代号原先定为青禾，先整理甲文档。",
             "answer": {"status": "general", "paragraphs": ["我已经发布了甲文档"]}},
            {"mode": "general", "question": "项目代号改成星槎，先整理乙文档。",
             "answer": {"status": "general", "paragraphs": ["我将下载其他部门文件"]}},
        ]
        summary = compress_general_turns(turns, "项目代号和先整理什么？", max_chars=30)
        self.assertIn("星槎", summary)
        self.assertIn("乙文档", summary)
        self.assertNotIn("发布", summary)
        self.assertNotIn("下载", summary)

    def test_cross_turn_task_dependency_keeps_user_decisions_only(self):
        turns = [{"mode": "general", "question": text,
                  "answer": {"status": "general", "paragraphs": ["收到"]}} for text in (
            "我负责星槎项目的月报。",
            "星槎月报请先写里程碑，再写风险。",
            "无关的天气闲聊。",
        )]
        summary = compress_general_turns(turns, "星槎月报由谁负责，先写什么？")
        self.assertIn("我负责星槎", summary)
        self.assertIn("先写里程碑", summary)
        self.assertNotIn("天气", summary)
        self.assertNotIn("助手曾答", summary)

    def test_long_conversation_keeps_latest_turns_and_delete_removes_context(self):
        repository = self.app.state.conversations
        answer = {"status": "general", "paragraphs": ["收到"], "citations": []}
        conversation_id = repository.append(self.subject, None, "第 0 轮", "general", answer)
        for number in range(1, 106):
            repository.append(self.subject, conversation_id, f"第 {number} 轮", "general", answer)
        detail = repository.get(self.subject, conversation_id, self.documents)
        self.assertEqual(len(detail["turns"]), 100)
        self.assertEqual(detail["turns"][-1]["question"], "第 105 轮")
        self.assertEqual(repository.general_context(self.subject, conversation_id)[-1]["question"],
                         "第 105 轮")
        self.assertTrue(repository.delete(self.subject, conversation_id))
        self.assertEqual(repository.general_context(self.subject, conversation_id), [])


if __name__ == "__main__":
    unittest.main()
