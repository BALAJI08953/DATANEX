import tempfile
import unittest
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from datanex.collections import CollectionJoinError, combine_related_frames


class RelatedFileJoinTests(unittest.TestCase):
    def setUp(self):
        self.main = pd.DataFrame({"order_id": [1, 2, 2, 4], "sales": [10, 20, 15, 5]})
        self.stock = pd.DataFrame({"order_id": [1, 2, 3], "store": ["North", "South", "West"]})

    def test_left_join_keeps_main_rows_and_reports_coverage(self):
        combined, report = combine_related_frames("sales.csv", self.main, [{
            "name": "store.csv", "frame": self.stock, "left_key": "order_id", "right_key": "order_id"
        }])
        self.assertEqual(len(combined), len(self.main))
        self.assertEqual(combined["store"].isna().sum(), 1)
        self.assertEqual(report[0]["main_rows_matched"], 3)
        self.assertAlmostEqual(report[0]["match_rate"], 75.0)
        self.assertEqual(len(self.main), 4, "The source frame must remain unchanged")

    def test_repeated_lookup_keys_require_explicit_choice(self):
        repeated = pd.DataFrame({"order_id": [1, 1, 2], "promotion": ["A", "B", "C"]})
        item = {"name": "promotions.csv", "frame": repeated, "left_key": "order_id", "right_key": "order_id"}
        with self.assertRaisesRegex(CollectionJoinError, "repeated values"):
            combine_related_frames("sales.csv", self.main, [item])
        item["allow_multiple"] = True
        check = {"name":"check.csv","frame":self.stock,"left_key":"order_id","right_key":"order_id"}
        combined, report = combine_related_frames("sales.csv", self.main, [item, check])
        self.assertEqual(len(combined), 5)
        self.assertEqual(report[0]["rows_after_join"], 5)
        self.assertEqual(report[1]["main_rows_checked"], 4, "Coverage must use original main-file rows, not rows expanded by an earlier join")

    def test_different_key_types_are_not_silently_coerced(self):
        related = pd.DataFrame({"order_id": ["1", "2"], "store": ["N", "S"]})
        with self.assertRaisesRegex(CollectionJoinError, "different data types"):
            combine_related_frames("sales.csv", self.main, [{
                "name": "store.csv", "frame": related, "left_key": "order_id", "right_key": "order_id"
            }])

    def test_join_cannot_exceed_configured_row_limit(self):
        many = pd.DataFrame({"order_id": [2] * 6, "value": list(range(6))})
        item = {"name": "detail.csv", "frame": many, "left_key": "order_id", "right_key": "order_id", "allow_multiple": True}
        with patch("datanex.collections.MAX_ROWS", 8):
            with self.assertRaisesRegex(CollectionJoinError, "above the 8-row limit"):
                combine_related_frames("sales.csv", self.main, [item])


class DatasetCollectionStorageTests(unittest.TestCase):
    def test_existing_dataset_table_gets_collection_column_without_rebuilding(self):
        from datanex import storage
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);database=root/"legacy.sqlite3"
            db=sqlite3.connect(database)
            try:
                db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE COLLATE NOCASE, password_hash TEXT NOT NULL, salt TEXT NOT NULL, organization TEXT NOT NULL, industry TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT NOT NULL)")
                db.execute("INSERT INTO users VALUES(1,'Legacy','legacy@example.test','hash','salt','Workspace','Retail','Owner','2026-01-01')")
                db.execute("CREATE TABLE datasets (id TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), name TEXT NOT NULL, industry TEXT NOT NULL, original_path TEXT NOT NULL, created_at TEXT NOT NULL, parent_id TEXT, description TEXT DEFAULT '')")
                db.execute("INSERT INTO datasets VALUES('old_dataset',1,'old.csv','Retail','old.csv','2026-01-01',NULL,'kept')")
                db.commit()
            finally:db.close()
            with patch.object(storage,"DATA_DIR",root),patch.object(storage,"UPLOAD_DIR",root/"uploads"),patch.object(storage,"DOCUMENT_DIR",root/"documents"),patch.object(storage,"DB_PATH",database):
                storage.init_db()
                row=storage.get_dataset(1,"old_dataset")
                self.assertEqual(row["description"],"kept")
                self.assertIsNone(row["collection_id"])

    def test_collection_saves_sources_and_combined_file_atomically(self):
        from datanex import storage
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(storage, "DATA_DIR", root), patch.object(storage, "UPLOAD_DIR", root / "uploads"), patch.object(storage, "DOCUMENT_DIR", root / "documents"), patch.object(storage, "DB_PATH", root / "test.sqlite3"):
                storage.init_db()
                ok, _ = storage.create_user("Bundle User", "bundle@example.test", "long-enough-password", "Workspace", "Retail", "Owner")
                self.assertTrue(ok)
                user = storage.authenticate("bundle@example.test", "long-enough-password")
                paths=[]
                for index in range(3):
                    path=root/f"file_{index}.csv";path.write_text("id,value\n1,ok\n",encoding="utf-8");paths.append(path)
                items=[
                    {"id":"source_a","name":"main.csv","path":paths[0]},
                    {"id":"source_b","name":"lookup.csv","path":paths[1]},
                    {"id":"combined","name":"combined.csv","path":paths[2],"parent_id":"source_a"},
                ]
                storage.save_dataset_collection(user["id"],"collection_a","Sales group","Retail",items)
                datasets=storage.list_datasets(user["id"])
                self.assertEqual(len(datasets),3)
                self.assertTrue(all(row["collection_id"]=="collection_a" for row in datasets))
                self.assertTrue(all(row["collection_name"]=="Sales group" for row in datasets))
                self.assertEqual(storage.get_dataset(user["id"],"combined")["parent_id"],"source_a")


if __name__ == "__main__":
    unittest.main()
