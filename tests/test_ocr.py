import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from datanex import ocr


class OCRWorkflowTests(unittest.TestCase):
    def test_image_validation_and_pdf_page_streaming(self):
        image = Image.new("RGB", (40, 30), "white")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = buffer.getvalue()
        self.assertEqual(ocr.validate_upload("scan.png", payload), "png")
        self.assertEqual(ocr.preview_first_page("scan.png", payload).size, (40, 30))
        with self.assertRaises(ocr.OCRInputError):
            ocr.validate_upload("scan.txt", payload)
        import pymupdf
        pdf = pymupdf.open()
        for _ in range(2):
            page = pdf.new_page()
            page.insert_text((72, 72), "Invoice total: 12.00")
        pdf_bytes = pdf.tobytes()
        pdf.close()
        pages = list(ocr._iter_pages("pdf", pdf_bytes))
        self.assertEqual([item[1] for item in pages], [1, 2])
        self.assertEqual([item[3] for item in pages], [2, 2])

    def test_extraction_validation_and_source_trace(self):
        lines = [
            {"text": "Receipt: RCP-4821", "confidence": 0.99, "page": 1, "bbox": [[5, 5]]},
            {"text": "Date: 2026-12-04", "confidence": 0.97, "page": 1, "bbox": [[5, 20]]},
            {"text": "Total: 32.40", "confidence": 0.98, "page": 1, "bbox": [[5, 35]]},
        ]
        result = ocr.extract_fields(lines, "Retail", "retail_receipt")
        values = {item["key"]: item["value"] for item in result["fields"]}
        self.assertEqual(values["receipt_number"], "RCP-4821")
        self.assertEqual(values["total"], "32.40")
        receipt = next(item for item in result["fields"] if item["key"] == "receipt_number")
        self.assertEqual(receipt["source"]["page"], 1)
        self.assertFalse([issue for issue in ocr.validate_review("retail_receipt", "Retail", result) if issue["severity"] == "error"])
        values["total"] = ""
        result["fields"] = [{**item, "value": values[item["key"]]} for item in result["fields"]]
        self.assertTrue(any(issue["severity"] == "error" for issue in ocr.validate_review("retail_receipt", "Retail", result)))

    def test_healthcare_ocr_schemas_exclude_clinical_identifiers(self):
        schemas = ocr.document_types("Healthcare")
        fields = {field[0].lower() for schema in schemas.values() for field in schema["fields"]}
        for forbidden in ("patient_id", "diagnosis", "treatment"):
            self.assertNotIn(forbidden, fields)

    @unittest.skipUnless(os.name == "nt", "OCR document-at-rest encryption uses Windows DPAPI")
    def test_saved_document_is_account_scoped_and_encrypted(self):
        from datanex import storage
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(storage, "DATA_DIR", root), patch.object(storage, "UPLOAD_DIR", root / "uploads"), patch.object(storage, "DOCUMENT_DIR", root / "documents"), patch.object(storage, "DB_PATH", root / "test.sqlite3"):
                storage.init_db()
                ok, _ = storage.create_user("OCR User", "ocr@example.test", "long-enough-password", "Workspace", "Retail", "Owner")
                self.assertTrue(ok)
                user = storage.authenticate("ocr@example.test", "long-enough-password")
                raw = b"synthetic receipt source"
                document_id = "d" * 32
                path, digest = storage.store_document_bytes(user["id"], document_id, "receipt.png", raw)
                extracted = {"raw_text": "Total: 32.40", "fields": [{"key": "total", "value": "32.40"}]}
                storage.save_document_record(document_id, user["id"], "Retail", "retail_receipt", "receipt.png", path, digest, "review", extracted)
                self.assertNotEqual(path.read_bytes(), raw)
                self.assertEqual(storage.read_document_bytes(user["id"], document_id), raw)
                self.assertEqual(storage.get_document(user["id"], document_id)["extracted"], extracted)
                self.assertNotIn("extracted", storage.list_documents(user["id"])[0])


if __name__ == "__main__":
    unittest.main()
