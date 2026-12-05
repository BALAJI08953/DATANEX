import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from datanex import engine
from datanex.business_intel import recommendations
from datanex.email_service import EmailConfigurationError, development_reset_link_enabled, validate_production


class EngineTests(unittest.TestCase):
    def test_industry_insights_are_evidence_based_and_complete(self):
        retail = pd.DataFrame({"product_name": ["A", "B", "A"], "sales": [10, 3, 8], "inventory": [2, 0, 5]})
        insights = recommendations(retail, "Retail")
        self.assertGreaterEqual(len(insights), 2)
        self.assertTrue(all({"Finding", "Evidence", "Business implication", "Potential impact", "Recommended action", "Confidence", "Time horizon"} <= item.keys() for item in insights))
        self.assertTrue(any("no lost-sales" in item["Potential impact"].lower() or "unknown" in item["Potential impact"].lower() for item in insights))

    def test_healthcare_insight_does_not_make_clinical_claims(self):
        frame = pd.DataFrame({"appointment_date": pd.date_range("2026-01-01", periods=6, freq="D")})
        insights = recommendations(frame, "Healthcare")
        self.assertTrue(insights)
        self.assertTrue(all("diagnos" not in str(item).lower() and "treatment" not in str(item).lower() for item in insights))

    def test_profile_and_duplicate_detection(self):
        frame = pd.DataFrame({"amount": [1, 2, 2, None], "group": ["a", "b", "b", "c"]})
        result = engine.profile(frame)
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertTrue((engine.issues(frame)["Issue"] == "Duplicate rows").any())

    def test_cleaning_creates_copy_and_reports_actions(self):
        original = pd.DataFrame({"value": [1.0, None, 3.0], "kind": ["a", "", "a"]})
        cleaned, summary = engine.clean(original, "Median", None, False, True)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(original["value"].isna().sum(), 1)
        self.assertEqual(cleaned["value"].isna().sum(), 0)
        self.assertGreater(len(summary["actions"]), 0)

    def test_unsupported_upload_is_rejected(self):
        with self.assertRaises(ValueError):
            engine.read_dataset("payload.json", b"{}")

    def test_configured_row_limit_is_enforced(self):
        with patch.object(engine, "MAX_ROWS", 1):
            with self.assertRaisesRegex(ValueError, "row limit"):
                engine.read_dataset("two.csv", b"x\n1\n2\n")

    def test_csv_and_excel_ingestion(self):
        csv = b"amount,kind\n2,a\n4,b\n"
        self.assertEqual(engine.read_dataset("sample.csv", csv).shape, (2, 2))
        source = pd.DataFrame({"x": [1, 2]})
        from io import BytesIO
        buffer = BytesIO()
        source.to_excel(buffer, index=False)
        self.assertEqual(engine.read_dataset("sample.xlsx", buffer.getvalue()).shape, (2, 1))

    def test_regression_and_classification_evaluation(self):
        rng = __import__("numpy").random.default_rng(7)
        x = rng.normal(size=90)
        frame = pd.DataFrame({"x": x, "group": ["a" if v < 0 else "b" for v in x], "target": 2*x + 3})
        regression = engine.evaluate_model(frame, "target", ["x", "group"], "regression", "Linear Regression")
        self.assertIn("MAE", regression["holdout"])
        self.assertEqual(regression["cv"]["folds"], 5)
        self.assertAlmostEqual(float(regression["pipeline"].predict(pd.DataFrame({"x":[0.0],"group":["a"]}))[0]),3.0,places=1)
        class_frame = frame.assign(label=(x > 0).astype(int))
        classification = engine.evaluate_model(class_frame, "label", ["x", "group"], "classification", "Logistic Regression")
        self.assertIn("F1 (weighted)", classification["holdout"])
        self.assertEqual(len(classification["confusion"]), 2)


class StorageTests(unittest.TestCase):
    def test_registration_hashes_password_and_authenticates(self):
        from datanex import storage
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(storage, "DATA_DIR", root), patch.object(storage, "UPLOAD_DIR", root / "uploads"), patch.object(storage, "DB_PATH", root / "test.sqlite3"):
                storage.init_db()
                ok, _ = storage.create_user("Taylor", "taylor@example.com", "long-enough-password", "Northstar", "Retail", "Analyst")
                self.assertTrue(ok)
                self.assertIsNone(storage.authenticate("taylor@example.com", "incorrect-password"))
                user = storage.authenticate("taylor@example.com", "long-enough-password")
                self.assertEqual(user["industry"], "Retail")
                self.assertNotIn("password_hash", user)
                with storage.connect() as db:
                    password_hash = db.execute("SELECT password_hash FROM users WHERE id=?", (user["id"],)).fetchone()[0]
                self.assertNotIn("long-enough-password", password_hash)
                status, token = storage.request_password_reset("taylor@example.com")
                self.assertEqual(status,"created")
                import hashlib
                with storage.connect() as db:
                    stored_token_hash=db.execute("SELECT token_hash FROM password_reset_tokens LIMIT 1").fetchone()[0]
                self.assertEqual(stored_token_hash,hashlib.sha256(token.encode()).hexdigest())
                ok,_=storage.consume_password_reset(token,"new-secure-password")
                self.assertTrue(ok)
                self.assertIsNotNone(storage.authenticate("taylor@example.com","new-secure-password"))
                ok,_=storage.consume_password_reset(token,"another-secure-password")
                self.assertFalse(ok)
                unknown_status,unknown_token=storage.request_password_reset("nobody@example.com")
                self.assertEqual(unknown_status,"accepted")
                self.assertIsNone(unknown_token)
                storage.update_profile(user["id"],"Taylor Updated","Northstar Two","Retail","Owner")
                self.assertTrue(storage.change_password(user["id"],"new-secure-password","final-secure-password")[0])
                self.assertIsNotNone(storage.authenticate("taylor@example.com","final-secure-password"))
                # Applying the startup migration again preserves users and their credentials.
                storage.init_db()
                self.assertIsNotNone(storage.authenticate("taylor@example.com","final-secure-password"))
                status,expired_token=storage.request_password_reset("taylor@example.com")
                self.assertEqual(status,"created")
                with storage.connect() as db:
                    db.execute("UPDATE password_reset_tokens SET expires_at='2000-01-01T00:00:00+00:00' WHERE token_hash=?",(hashlib.sha256(expired_token.encode()).hexdigest(),))
                self.assertFalse(storage.consume_password_reset(expired_token,"another-final-password")[0])
                self.assertEqual(storage.request_password_reset("taylor@example.com")[0],"created")
                self.assertEqual(storage.request_password_reset("taylor@example.com")[0],"rate_limited")


class EmailConfigTests(unittest.TestCase):
    def test_development_reset_link_is_loopback_only_and_never_production(self):
        with patch.dict("os.environ",{"DATANEX_ENV":"development"},clear=True):
            self.assertTrue(development_reset_link_enabled("127.0.0.1"))
            self.assertTrue(development_reset_link_enabled("localhost"))
            self.assertFalse(development_reset_link_enabled("0.0.0.0"))
        with patch.dict("os.environ",{"DATANEX_ENV":"development","DATANEX_SHOW_DEV_RESET_LINK":"true"},clear=True):
            self.assertFalse(development_reset_link_enabled("0.0.0.0"))
            self.assertTrue(development_reset_link_enabled("127.0.0.1"))
        with patch.dict("os.environ",{"DATANEX_ENV":"production","DATANEX_SHOW_DEV_RESET_LINK":"true"},clear=True):
            self.assertFalse(development_reset_link_enabled("127.0.0.1"))

    def test_production_requires_https_and_provider(self):
        from unittest.mock import patch
        with patch.dict("os.environ",{"DATANEX_ENV":"production","APP_BASE_URL":"http://example.test"},clear=True):
            with self.assertRaises(EmailConfigurationError): validate_production()
        with patch.dict("os.environ",{"DATANEX_ENV":"production","APP_BASE_URL":"https://example.test"},clear=True):
            with self.assertRaises(EmailConfigurationError): validate_production()
        with patch.dict("os.environ",{"DATANEX_ENV":"production","APP_BASE_URL":"https://example.test","RESEND_API_KEY":"re_test","EMAIL_FROM":"DataNex <no-reply@example.test>"},clear=True):
            validate_production()


if __name__ == "__main__":
    unittest.main()
