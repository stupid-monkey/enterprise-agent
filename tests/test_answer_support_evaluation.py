import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from eval.answer_support_verifier import OpenAIEvidenceVerifierModel
from eval.evaluate_answer_support import REPORT, evaluate, load_inputs, load_retrieval_inputs


class FakeModel:
    last_usage = None

    def __init__(self):
        self.calls = []

    def complete(self, question, answer, quote):
        self.calls.append(question)
        if "每月最多" in question:
            return {"verdict": "insufficient", "evidence_span": "每次最多报销一百五十元",
                    "reason_code": "wrong_scope"}
        return {"verdict": "supported", "evidence_span": quote,
                "reason_code": "direct"}


class AnswerSupportEvaluationTests(unittest.TestCase):
    @unittest.skipUnless(REPORT.is_file(), "requires unpublished evaluation report")
    def test_fixture_matches_frozen_report_and_offline_path(self):
        report, claims, cases, documents = load_inputs()
        self.assertEqual((len(claims), len(cases)), (21, 21))
        offline = evaluate(report, claims, cases, documents,
                           selected={"repair_cap", "rollout_denied"})
        self.assertEqual((offline["model_calls"], offline["measured"]), (0, 1))
        self.assertEqual(offline["rows"][0]["status"], "not_run")
        self.assertEqual(offline["rows"][1]["status"], "insufficient")
        model = FakeModel()
        result = evaluate(report, claims, cases, documents, model=model,
                          selected={"repair_cap", "repair_monthly_cap", "rollout_denied"})
        self.assertEqual((result["model_calls"], result["measured"], result["correct"]), (2, 3, 3))
        self.assertEqual(len(model.calls), 2)

    def test_responses_adapter_bounds_output_and_disables_storage(self):
        client = MagicMock()
        client.responses.create.return_value.output_text = json.dumps({
            "verdict": "insufficient", "evidence_span": "", "reason_code": "missing_fact"})
        with patch("eval.answer_support_verifier.create_llm_client", return_value=client), \
                patch.dict(os.environ, {"EVIDENCE_VERIFIER_API_STYLE": "responses"}):
            model = OpenAIEvidenceVerifierModel()
            result = model.complete("问题", "答案", "引句")
        self.assertEqual(result["verdict"], "insufficient")
        self.assertFalse(client.responses.create.call_args.kwargs["store"])
        self.assertLessEqual(client.responses.create.call_args.kwargs["max_output_tokens"], 350)

    def test_chat_completions_adapter(self):
        client = MagicMock()
        client.chat.completions.create.return_value.choices[0].message.content = json.dumps({
            "verdict": "contradicted", "evidence_span": "", "reason_code": "conflict"})
        with patch("eval.answer_support_verifier.create_llm_client", return_value=client), \
                patch.dict(os.environ, {"EVIDENCE_VERIFIER_API_STYLE": "chat_completions"}):
            model = OpenAIEvidenceVerifierModel()
            result = model.complete("问题", "答案", "引句")
        self.assertEqual(result["verdict"], "contradicted")

    @unittest.skipUnless(REPORT.is_file(), "requires unpublished evaluation report")
    def test_tampered_source_or_hash_is_rejected(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            report["document_sha256"] = "0" * 64
            path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "DATASET_HASH_MISMATCH"):
                load_inputs(path)
            report["document_sha256"] = json.loads(REPORT.read_text(encoding="utf-8"))["document_sha256"]
            report["results"][0]["quote"] = "这句话不在来源中。"
            path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "QUOTE_PROVENANCE_INVALID"):
                load_inputs(path)

    @unittest.skipUnless(Path("eval/pg_hybrid_source_group_v4_first_2026_10_30.json").is_file(),
                         "requires unpublished retrieval report")
    def test_new_source_group_uses_retrieval_inputs_without_handwritten_claims(self):
        path = Path("eval/pg_hybrid_source_group_v4_first_2026_10_30.json")
        report, cases, documents = load_retrieval_inputs(path)
        self.assertEqual((report["dataset"], len(cases), len(documents)),
                         ("source-group-v4", 19, 10))


if __name__ == "__main__":
    unittest.main()
