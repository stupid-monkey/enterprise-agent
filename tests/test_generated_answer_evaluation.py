import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval.evaluate_answer_support import REPORT, load_inputs
from eval.evaluate_generated_answers import evaluate, review_cards


class FakeGenerator:
    last_usage = None

    def __init__(self):
        self.calls = 0

    def complete(self, question, source_text):
        self.calls += 1
        if "每月" in question:
            return {"claims": []}
        return {"claims": [{"text": "每次最多报销一百五十元。",
                            "evidence_span": "每次最多报销一百五十元"}]}


class FakeVerifier:
    last_usage = None

    def complete(self, question, answer, quote):
        return {"verdict": "supported", "evidence_span": quote,
                "reason_code": "direct"}


class GeneratedAnswerEvaluationTests(unittest.TestCase):
    def test_cli_refuses_to_overwrite_report_before_live_call(self):
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "first.json"
            existing.write_text("first run", encoding="utf-8")
            result = subprocess.run([
                sys.executable, "-m", "eval.evaluate_generated_answers",
                "--live", "--case", "relocation_deadline", "--output", str(existing),
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output already exists", result.stderr)
            self.assertEqual(existing.read_text(encoding="utf-8"), "first run")

    @unittest.skipUnless(REPORT.is_file(), "requires unpublished evaluation report")
    def test_offline_and_fake_model_paths(self):
        report, _, cases, documents = load_inputs()
        selected = {"repair_cap", "repair_monthly_cap", "rollout_denied"}
        offline = evaluate(report, cases, documents, selected=selected)
        self.assertEqual((offline["generator_calls"], offline["no_source_refusals"]), (0, 1))
        self.assertEqual(offline["answers"], 0)
        generator = FakeGenerator()
        result = evaluate(report, cases, documents, generator=generator,
                          verifier=FakeVerifier(), selected=selected)
        self.assertEqual((result["generator_calls"], result["no_source_refusals"],
                          result["model_refusals"], result["answers"]), (2, 1, 1, 1))
        self.assertEqual(result["answerability_matches"], 3)
        self.assertEqual(result["verifier_supported_answers"], 1)
        self.assertEqual(generator.calls, 2)
        cards = review_cards(result, documents)
        self.assertEqual(len(cards), 3)
        self.assertNotIn("expected_answerable", cards[0])
        self.assertIsNone(cards[0]["human_answer_supported"])


if __name__ == "__main__":
    unittest.main()
