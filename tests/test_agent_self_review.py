import copy
import json
import unittest
from pathlib import Path

from eval.score_agent_self_review import score


class AgentSelfReviewTests(unittest.TestCase):
    def setUp(self):
        root = Path("eval")
        if not all((root / name).is_file() for name in (
            "generated_answers_source_group_v5_first_2026_10_31.json",
            "agent_self_review_source_group_v5_2026_10_31.json",
        )):
            self.skipTest("requires unpublished evaluation reports")
        self.report = json.loads((root / "generated_answers_source_group_v5_first_2026_10_31.json")
                                 .read_text(encoding="utf-8"))
        self.review = json.loads((root / "agent_self_review_source_group_v5_2026_10_31.json")
                                 .read_text(encoding="utf-8"))

    def test_result_is_separate_from_human_review(self):
        result = score(self.report, self.review)
        self.assertEqual((result["cases"], result["answer_supported"],
                          result["citation_strict_supported"],
                          result["citation_context_supported"], result["refusal_appropriate"]),
                         (22, 10, 8, 10, 12))
        self.assertFalse(result["reviewer_independent"])
        self.assertEqual(set(result["citation_context_dependent"]),
                         {"restore_drill_target", "customer_export_retention"})

    def test_missing_case_invalid_label_or_fake_independence_is_rejected(self):
        review = copy.deepcopy(self.review)
        review["rows"].pop()
        with self.assertRaisesRegex(ValueError, "AGENT_REVIEW_CASE_SET_MISMATCH"):
            score(self.report, review)
        review = copy.deepcopy(self.review)
        review["rows"][0]["citation_supported"] = None
        with self.assertRaisesRegex(ValueError, "AGENT_REVIEW_LABEL_INVALID"):
            score(self.report, review)
        review = copy.deepcopy(self.review)
        review["reviewer_independent"] = True
        with self.assertRaisesRegex(ValueError, "AGENT_REVIEW_PROVENANCE_INVALID"):
            score(self.report, review)


if __name__ == "__main__":
    unittest.main()
