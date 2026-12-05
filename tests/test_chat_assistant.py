import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException

from datanex import api, chat, storage


class ChatAssistantTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patches = [patch.object(storage, "DATA_DIR", root),
                        patch.object(storage, "UPLOAD_DIR", root / "uploads"),
                        patch.object(storage, "DOCUMENT_DIR", root / "documents"),
                        patch.object(storage, "DB_PATH", root / "chat.sqlite3")]
        for item in self.patches: item.start()
        storage.init_db()
        ok, _ = storage.create_user("Chat Owner", "chat@example.test", "long-enough-password", "Test Store", "Retail", "Owner")
        self.assertTrue(ok)
        self.user = storage.authenticate("chat@example.test", "long-enough-password")
        self.dataset_id = uuid.uuid4().hex
        storage.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.path = storage.UPLOAD_DIR / f"{self.dataset_id}.csv"
        pd.DataFrame({"product_name": ["Tea", "Coffee", "Tea"], "revenue": [100, 200, 80], "cost_of_goods_sold": [70, 110, 50]}).to_csv(self.path, index=False)
        storage.save_dataset(self.user["id"], self.dataset_id, "sales.csv", "Retail", self.path)

    def tearDown(self):
        for item in reversed(self.patches): item.stop()
        self.temp.cleanup()

    def test_product_revenue_is_calculated_from_owned_dataset(self):
        result = api.chat_answer({"question": "Which product generates the most revenue?", "dataset_id": self.dataset_id}, self.user)
        self.assertIn("Coffee", result["answer"])
        self.assertIn("200.00", result["answer"])
        self.assertEqual(result["provider"], "deterministic")
        self.assertEqual(len(api.get_chat_conversation(result["conversation_id"], self.user)["messages"]), 2)

    def test_profit_margin_uses_cost_and_revenue_fields(self):
        result = chat.answer(pd.read_csv(self.path), "Retail", "Which product has the lowest profit margin?")
        self.assertIn("Tea", result["answer"])
        self.assertIn("33.3%", result["answer"])

    def test_followup_uses_prior_product_context(self):
        frame = pd.read_csv(self.path)
        result = chat.answer(frame, "Retail", "What about their margins?", [
            {"role": "user", "content": "Which products generate the most revenue?"},
            {"role": "assistant", "content": "Coffee has the most revenue."},
        ])
        self.assertIn("highest observed gross margin", result["answer"])

    def test_feedback_is_saved_only_for_owned_assistant_messages(self):
        result = api.chat_answer({"question": "Which product generates the most revenue?", "dataset_id": self.dataset_id}, self.user)
        conversation = api.get_chat_conversation(result["conversation_id"], self.user)
        message_id = conversation["messages"][-1]["id"]
        self.assertEqual(api.chat_message_feedback(message_id, {"rating": "helpful"}, self.user), {"ok": True})
        self.assertEqual(api.get_chat_conversation(result["conversation_id"], self.user)["messages"][-1]["rating"], "helpful")

    def test_missing_cost_does_not_claim_profit(self):
        result = chat.answer(pd.DataFrame({"product": ["Tea"], "revenue": [100]}), "Retail", "Which product is losing money?")
        self.assertIn("can’t be calculated reliably", result["answer"])

    def test_conversation_cannot_be_read_by_another_account(self):
        result = api.chat_answer({"question": "How many rows?"}, self.user)
        created, _ = storage.create_user("Other Owner", "other-chat@example.test", "other-long-password", "Other", "Retail", "Owner")
        self.assertTrue(created)
        other = storage.authenticate("other-chat@example.test", "other-long-password")
        with self.assertRaises(HTTPException) as raised:
            api.get_chat_conversation(result["conversation_id"], other)
        self.assertEqual(raised.exception.status_code, 404)

    def test_forecasting_is_declined_without_validated_forecast(self):
        result = chat.answer(pd.DataFrame({"transaction_date": ["2026-01-01"], "quantity_sold": [4]}), "Retail", "Forecast next month’s demand")
        self.assertIn("does not currently run a validated chronological forecast", result["answer"])

    def test_healthcare_department_wait_uses_average_not_total(self):
        frame = pd.DataFrame({"department": ["A", "A", "B"], "wait_minutes": [10, 10, 25]})
        result = chat.answer(frame, "Healthcare", "Which department has the longest wait?")
        self.assertIn("B has the highest", result["answer"])
        self.assertIn("25.00", result["answer"])

    def test_manufacturing_defect_share_uses_inspected_denominator(self):
        frame = pd.DataFrame({"machine_id": ["A", "A", "B"], "defect_count": [2, 2, 3], "inspected_units": [100, 100, 20]})
        result = chat.answer(frame, "Manufacturing", "Which production line has more defects?")
        self.assertIn("B has the highest observed defect share", result["answer"])
        self.assertIn("15.00%", result["answer"])

    def test_recommendations_reuse_measured_industry_intelligence(self):
        frame = pd.read_csv(self.path)
        result = chat.answer(frame, "Retail", "What should I investigate to improve performance?")
        self.assertEqual(result["source"], "industry_analysis")
        self.assertIn("Recorded revenue", result["answer"])
        self.assertIn("Information still needed", result["answer"])

    def test_healthcare_insurance_suggestions_match_fields_not_generic_hospital_ops(self):
        frame = pd.DataFrame({"age": [22, 55], "sex": ["f", "m"], "bmi": [21.0, 30.0], "smoker": ["no", "yes"], "region": ["north", "south"], "charges": [1200, 4800]})
        context = chat.dataset_context(frame, "Healthcare")
        self.assertEqual(context["suitability"], "Healthcare insurance cost data")
        self.assertNotIn("How do recorded charges differ by smoking status?", context["suggestions"])
        self.assertFalse(any("visits peak" in item or "department" in item for item in context["suggestions"]))

    def test_context_api_checks_dataset_ownership_and_returns_metadata(self):
        result = api.chat_context(self.dataset_id, self.user)
        self.assertIn("rows", result["summary"])
        self.assertTrue(result["suggestions"])

    def test_chat_routes_are_registered(self):
        paths = {route.path for route in api.app.routes}
        self.assertIn("/api/chat/answer", paths)
        self.assertIn("/api/chat/context", paths)
        self.assertIn("/api/chat/conversations/{conversation_id}", paths)

    def test_insurance_charge_question_is_answered_as_insurance_not_hospital_ops(self):
        frame = pd.DataFrame({"age": [22, 55], "smoker": ["no", "yes"], "charges": [1200, 4800]})
        result = chat.answer(frame, "Healthcare", "How do recorded charges differ by smoking status?")
        self.assertIn("yes has the highest average recorded charges", result["answer"])
        self.assertIn("not evidence that the grouping factor caused", result["answer"])

    def test_domain_definition_is_not_presented_as_dataset_finding(self):
        result = chat.answer(None, "Retail", "What is gross margin?")
        self.assertIn("General Retail guidance", result["answer"])
        self.assertIn("not a conclusion calculated from your dataset", result["answer"])

    def test_individual_insurance_question_returns_cohort_charges_with_limits(self):
        frame = pd.DataFrame({"age": [20, 20, 20, 20], "smoker": ["no", "no", "no", "yes"],
                              "children": [0, 0, 0, 0], "bmi": [19.0, 22.0, 26.0, 20.0],
                              "region": ["north", "south", "east", "west"], "charges": [1000.0, 2000.0, 3000.0, 9000.0]})
        result = chat.answer(frame, "Healthcare", "What insurance amount for a 20 years old with no smoking habits and slim person no children?")
        self.assertIn("median recorded **charges** of **2,000.00**", result["answer"])
        self.assertIn("3 matching records", result["answer"])
        self.assertIn("not an insurer quote", result["answer"])
        self.assertIn("not converted into a guessed BMI", result["answer"])
        self.assertIn("no medical history is needed", result["answer"])
        self.assertNotIn("Share a numeric BMI", result["answer"])

    def test_insurance_quote_request_asks_only_for_dataset_fields(self):
        frame = pd.DataFrame({"age": [20], "smoker": ["no"], "children": [0], "bmi": [21], "sex": ["female"], "region": ["north"], "charges": [1000]})
        result = chat.answer(frame, "Healthcare", "What is my specific insurance premium?")
        self.assertIn("please provide age, smoking status, number of children/dependents", result["answer"])
        self.assertIn("ask for medical history", result["answer"])


if __name__ == "__main__":
    unittest.main()
