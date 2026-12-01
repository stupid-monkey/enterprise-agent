import json
import unittest
from pathlib import Path

from eval.evaluate_answer_support import load_retrieval_inputs
from eval.prepare_generated_answer_review import prepare, render_html, validate_context
from eval.score_generated_answer_review import score


class PrepareGeneratedAnswerReviewTests(unittest.TestCase):
    @unittest.skipUnless(all(Path("eval", name).is_file() for name in (
        "pg_hybrid_source_group_v4_first_2026_10_30.json",
        "generated_answers_source_group_v4_first_2026_10_30.json",
        "generated_answer_review_source_group_v4_2026_10_30.json",
    )), "requires unpublished evaluation reports")
    def test_packet_contains_only_role_authorized_sources_and_stays_scoreable(self):
        retrieval = Path("eval/pg_hybrid_source_group_v4_first_2026_10_30.json")
        report = json.loads(Path("eval/generated_answers_source_group_v4_first_2026_10_30.json")
                            .read_text(encoding="utf-8"))
        cards = json.loads(Path("eval/generated_answer_review_source_group_v4_2026_10_30.json")
                           .read_text(encoding="utf-8"))
        _, cases, documents = load_retrieval_inputs(retrieval)
        prepared = prepare(report, cards, cases, documents)
        by_case = {card["case"]: card for card in prepared}
        employee_titles = {source["title"] for source in
                           by_case["secret_denied"]["review_context"]["authorized_sources"]}
        outsider_titles = {source["title"] for source in
                           by_case["night_amount"]["review_context"]["authorized_sources"]}
        mismatch_titles = {source["title"] for source in
                           by_case["area_mismatch"]["review_context"]["authorized_sources"]}
        self.assertNotIn("保密项目合同节点", employee_titles)
        self.assertNotIn("弹性打卡未发布草案", employee_titles)
        self.assertEqual(outsider_titles, {"另一组织夜班补贴"})
        self.assertNotIn("移动应用发布门禁", mismatch_titles)
        self.assertEqual(score(report, prepared, documents)["reviewed"], 0)
        self.assertNotIn("expected_answerable", prepared[0])
        self.assertNotIn("expected_key", prepared[0])
        self.assertNotIn("verifier_checks", prepared[0])
        validate_context(report, prepared, cases, documents)
        prepared[0]["review_context"]["authorized_sources"][0]["text"] = "被改动"
        with self.assertRaisesRegex(ValueError, "REVIEW_CONTEXT_CHANGED"):
            validate_context(report, prepared, cases, documents)

    def test_render_escapes_script_closer_in_source_data(self):
        html = render_html([{"source_text": "</script><script>alert(1)</script>"}])
        self.assertNotIn("</script><script>alert(1)</script>", html)
        self.assertIn("\\u003c/script\\u003e", html)


if __name__ == "__main__":
    unittest.main()
