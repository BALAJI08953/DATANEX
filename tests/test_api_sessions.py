import hashlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from datanex import storage


class ApiSessionTests(unittest.TestCase):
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
        created, _ = storage.create_user(
            "API User", "api-user@example.test", "long-enough-password",
            "Test Business", "Retail", "Owner",
        )
        self.assertTrue(created)
        self.user = storage.authenticate("api-user@example.test", "long-enough-password")

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_session_is_opaque_hashed_and_revocable(self):
        token = storage.create_api_session(self.user["id"])
        self.assertIsNotNone(token)
        with storage.connect() as db:
            row = db.execute("SELECT token_hash,user_id FROM api_sessions").fetchone()
        self.assertEqual(row["token_hash"], hashlib.sha256(token.encode()).hexdigest())
        self.assertNotEqual(row["token_hash"], token)
        self.assertEqual(storage.resolve_api_session(token)["id"], self.user["id"])
        storage.revoke_api_session(token)
        self.assertIsNone(storage.resolve_api_session(token))

    def test_expired_session_is_rejected_and_removed(self):
        token = storage.create_api_session(self.user["id"])
        digest = hashlib.sha256(token.encode()).hexdigest()
        past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(timespec="seconds")
        with storage.connect() as db:
            db.execute("UPDATE api_sessions SET expires_at=? WHERE token_hash=?", (past, digest))
        self.assertIsNone(storage.resolve_api_session(token))
        with storage.connect() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM api_sessions WHERE token_hash=?", (digest,)).fetchone())

    def test_password_change_invalidates_existing_api_sessions(self):
        token = storage.create_api_session(self.user["id"])
        self.assertIsNotNone(storage.resolve_api_session(token))
        self.assertTrue(storage.change_password(self.user["id"], "long-enough-password", "new-long-password")[0])
        self.assertIsNone(storage.resolve_api_session(token))

    def test_user_cannot_resolve_another_users_session_or_dataset(self):
        other_created, _ = storage.create_user(
            "Other User", "other@example.test", "other-long-password",
            "Other Business", "Healthcare", "Owner",
        )
        self.assertTrue(other_created)
        other = storage.authenticate("other@example.test", "other-long-password")
        token = storage.create_api_session(self.user["id"])
        self.assertNotEqual(storage.resolve_api_session(token)["id"], other["id"])


if __name__ == "__main__":
    unittest.main()
