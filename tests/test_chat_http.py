import json
import http.client
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import uvicorn

from datanex import api, storage


class ChatHTTPIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.patches = [patch.object(storage, "DATA_DIR", root),
                       patch.object(storage, "UPLOAD_DIR", root / "uploads"),
                       patch.object(storage, "DOCUMENT_DIR", root / "documents"),
                       patch.object(storage, "DB_PATH", root / "integration.sqlite3")]
        for item in cls.patches: item.start()
        storage.init_db()
        created, _ = storage.create_user("HTTP Chat", "http-chat@example.test", "long-enough-password", "Test Shop", "Retail", "Owner")
        if not created: raise RuntimeError("Could not create temporary chat integration account")
        cls.token = storage.create_api_session(storage.authenticate("http-chat@example.test", "long-enough-password")["id"])
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            cls.port = probe.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=cls.port, log_level="critical", lifespan="on"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 12
        while time.time() < deadline:
            try:
                connection = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=1)
                connection.request("GET", "/api/health")
                response = connection.getresponse(); response.read(); connection.close()
                if response.status == 200: break
            except Exception:
                time.sleep(.1)
        else:
            cls.server.should_exit = True
            raise RuntimeError("FastAPI integration server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        for item in reversed(cls.patches): item.stop()
        cls.temp.cleanup()

    def setUp(self):
        self.session = self.token

    def request(self, path, method="GET", body=None, authenticated=True):
        headers = {}
        if authenticated: headers["Cookie"] = f"datanex_api_session={self.session}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["X-DataNex-Request"] = "1"
            data = json.dumps(body).encode()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse(); result = response.read().decode(); connection.close()
        return response.status, json.loads(result)

    def test_chat_routes_end_to_end_through_http(self):
        status, context = self.request("/api/chat/context")
        self.assertEqual(status, 200)
        self.assertIn("What is gross margin?", context["suggestions"])

        status, answer = self.request("/api/chat/answer", "POST", {"question": "What is gross margin?"})
        self.assertEqual(status, 200)
        self.assertIn("Gross margin is sales revenue", answer["answer"])
        conversation_id = answer["conversation_id"]

        status, listing = self.request("/api/chat/conversations")
        self.assertEqual(status, 200)
        self.assertEqual(listing["conversations"][0]["id"], conversation_id)
        status, history = self.request(f"/api/chat/conversations/{conversation_id}")
        self.assertEqual(status, 200)
        self.assertEqual([item["role"] for item in history["messages"]], ["user", "assistant"])

        status, _ = self.request(f"/api/chat/messages/{answer['message_id']}/feedback", "POST", {"rating": "helpful"})
        self.assertEqual(status, 200)
        status, history = self.request(f"/api/chat/conversations/{conversation_id}")
        self.assertEqual(history["messages"][-1]["rating"], "helpful")

        status, _ = self.request(f"/api/chat/conversations/{conversation_id}", "DELETE", {})
        self.assertEqual(status, 200)
        status, missing = self.request(f"/api/chat/conversations/{conversation_id}")
        self.assertEqual(status, 404)
        self.assertIn("not found", missing["detail"].lower())

    def test_chat_http_rejects_unauthorized_request(self):
        status, body = self.request("/api/chat/conversations", authenticated=False)
        self.assertEqual(status, 401)
        self.assertIn("session has expired", body["detail"])


if __name__ == "__main__":
    unittest.main()
