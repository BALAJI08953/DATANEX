import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException

from datanex import api, storage


@unittest.skipUnless(os.name == "nt", "Document at-rest protection uses Windows DPAPI")
class DocumentImportApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(storage, "DATA_DIR", self.root),
            patch.object(storage, "UPLOAD_DIR", self.root / "uploads"),
            patch.object(storage, "DOCUMENT_DIR", self.root / "documents"),
            patch.object(storage, "DB_PATH", self.root / "test.sqlite3"),
        ]
        for item in self.patches:
            item.start()
        storage.init_db()
        created, _ = storage.create_user("Import Owner", "import@example.test", "long-enough-password", "Test Shop", "Retail", "Owner")
        self.assertTrue(created)
        self.user = storage.authenticate("import@example.test", "long-enough-password")
        self.document_id = uuid.uuid4().hex
        self.extracted = {"fields": [
            {"key": "receipt_number", "value": "RCP-104", "confidence": 0.91, "status": "extracted"},
            {"key": "transaction_date", "value": "2026-12-04", "confidence": 0.94, "status": "extracted"},
            {"key": "total", "value": "32.40", "confidence": 0.96, "status": "extracted"},
        ]}
        source, digest = storage.store_document_bytes(self.user["id"], self.document_id, "receipt.png", b"private receipt bytes")
        storage.save_document_record(self.document_id, self.user["id"], "Retail", "retail_receipt", "receipt.png", source, digest, "approved", self.extracted)
        self.parent_id = uuid.uuid4().hex
        self.parent_path = storage.UPLOAD_DIR / f"{self.parent_id}.csv"
        storage.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{ "sales": 12.0, "store": "A" }]).to_csv(self.parent_path, index=False)
        storage.save_dataset(self.user["id"], self.parent_id, "sales.csv", "Retail", self.parent_path)

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_reviewed_document_import_creates_derived_version_and_is_one_time(self):
        result = api.import_document(self.document_id, {"parent_dataset_id": self.parent_id}, self.user)
        imported = storage.get_dataset(self.user["id"], result["dataset"]["id"])
        frame = pd.read_csv(imported["original_path"])
        self.assertEqual(imported["parent_id"], self.parent_id)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[-1]["receipt_number"], "RCP-104")
        self.assertEqual(frame.iloc[-1]["source_document_id"], self.document_id)
        self.assertEqual(storage.get_document(self.user["id"], self.document_id)["status"], "imported")
        with self.assertRaises(HTTPException) as raised:
            api.import_document(self.document_id, {"parent_dataset_id": self.parent_id}, self.user)
        self.assertEqual(raised.exception.status_code, 409)

    def test_import_rejects_a_dataset_owned_by_another_account(self):
        created, _ = storage.create_user("Other Owner", "other-import@example.test", "other-long-password", "Other Shop", "Retail", "Owner")
        self.assertTrue(created)
        other = storage.authenticate("other-import@example.test", "other-long-password")
        other_id = uuid.uuid4().hex
        other_path = storage.UPLOAD_DIR / f"{other_id}.csv"
        pd.DataFrame([{ "sales": 4 }]).to_csv(other_path, index=False)
        storage.save_dataset(other["id"], other_id, "other.csv", "Retail", other_path)
        with self.assertRaises(HTTPException) as raised:
            api.import_document(self.document_id, {"parent_dataset_id": other_id}, self.user)
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(storage.get_document(self.user["id"], self.document_id)["status"], "approved")

    def test_quality_route_reuses_engine_scores_and_returns_review_signals(self):
        result = api.dataset_data_quality(self.parent_id, self.user)
        self.assertEqual(result["quality"]["overall"], 100.0)
        self.assertEqual({item["name"] for item in result["features"]}, {"sales", "store"})
        self.assertIn("Constant feature", result["features"][0]["signals"])


if __name__ == "__main__":
    unittest.main()
