from __future__ import annotations

import threading
import unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.web import WebFetchError, fetch_url
from evolving_agent.workspace import Workspace


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/page")
            self.end_headers()
            return
        if self.path == "/page":
            body = b"""<!doctype html><title>Useful page</title>
                <style>secret css</style><script>secret js</script>
                <h1>Hello &amp; welcome</h1><p>Read <a href='/other?q=1'>more</a>.</p>"""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/binary":
            body = b"\x00\x01\x02"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        pass


class FetchUrlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_redirects_html_and_retains_absolute_link(self) -> None:
        result = fetch_url(self.base + "/redirect")
        self.assertIn("Hello & welcome", result)
        self.assertIn(self.base + "/other?q=1", result)
        self.assertIn("1 redirect(s)", result)
        self.assertNotIn("secret", result)

    def test_refuses_non_text_response(self) -> None:
        with self.assertRaisesRegex(WebFetchError, "not a text"):
            fetch_url(self.base + "/binary")

    def test_rejects_unsafe_or_malformed_inputs(self) -> None:
        for value in ("file:///etc/passwd", "http://user:pw@example.com", "http://x:bad"):
            with self.subTest(value=value), self.assertRaises(WebFetchError):
                fetch_url(value)
        with self.assertRaises(WebFetchError):
            fetch_url(self.base, timeout_seconds=True)  # type: ignore[arg-type]


class FetchToolTests(unittest.TestCase):
    def test_tool_is_published_and_translates_failures(self) -> None:
        workspace = Workspace(Path("."))
        tools = WorkspaceTools(workspace, CommandRunner(Path(".")))
        definition = next(item for item in tools.definitions() if item.name == "fetch_url")
        self.assertEqual(["url"], definition.input_schema["required"])
        with patch("evolving_agent.tools.fetch_url", side_effect=WebFetchError("offline")):
            with self.assertRaisesRegex(ToolFailureError, "offline"):
                tools.call("fetch_url", {"url": "https://example.com"})

    def test_tool_validates_timeout_before_fetching(self) -> None:
        workspace = Workspace(Path("."))
        tools = WorkspaceTools(workspace, CommandRunner(Path(".")))
        with patch("evolving_agent.tools.fetch_url") as mocked:
            with self.assertRaises(ToolFailureError):
                tools.call("fetch_url", {"url": "https://example.com", "timeout_seconds": 61})
            mocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
