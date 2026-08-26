from __future__ import annotations

import io
import hashlib
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.web import (
    SearchResult,
    WebFetchError,
    download_url,
    fetch_url,
    web_search,
)
from evolving_agent.workspace import Workspace


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/empty?"):
            body = b"<html><body><p>No results here</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/search?"):
            body = b"""<html><body>
                <a class='result__a' href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fguide&amp;x=1'>Example &amp; Guide</a>
                <a class='result__snippet'>A useful <b>current</b> reference.</a>
                <a class='result__a' href='https://direct.example/news'>Direct news</a>
                <div class='result__snippet'>Latest details.</div>
                <a class='result__a' href='javascript:bad'>Bad</a>
            </body></html>"""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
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
        if self.path == "/download":
            payload = io.BytesIO()
            with zipfile.ZipFile(payload, "w") as archive:
                archive.writestr(
                    "word/document.xml",
                    "<w:document xmlns:w='urn:w'><w:body><w:p><w:r>"
                    "<w:t>Remote report text</w:t></w:r></w:p></w:body></w:document>",
                )
            body = payload.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", "attachment; filename=report.docx")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/long":
            body = ("A" * 150 + "SECOND-PAGE").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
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

    def test_download_returns_exact_binary_with_metadata(self) -> None:
        result = download_url(self.base + "/binary")
        self.assertEqual(result.data, b"\x00\x01\x02")
        self.assertEqual(result.content_type, "application/octet-stream")
        self.assertEqual(result.sha256, hashlib.sha256(result.data).hexdigest())

    def test_download_follows_redirect_and_enforces_actual_size(self) -> None:
        result = download_url(self.base + "/redirect")
        self.assertEqual(result.redirects, 1)
        self.assertEqual(result.final_url, self.base + "/page")
        with self.assertRaisesRegex(WebFetchError, "download limit"):
            download_url(self.base + "/binary", max_bytes=2)

    def test_refuses_non_text_response(self) -> None:
        with self.assertRaisesRegex(WebFetchError, "not a text"):
            fetch_url(self.base + "/binary")

    def test_extracts_remote_document_from_content_disposition(self) -> None:
        result = fetch_url(self.base + "/download")
        self.assertIn("Remote report text", result)
        self.assertIn("Content-Type: application/octet-stream", result)

    def test_pages_long_remote_text(self) -> None:
        first = fetch_url(self.base + "/long", max_characters=100)
        self.assertIn("[characters 1-100 of 161]", first)
        self.assertIn("start_character=101", first)
        second = fetch_url(self.base + "/long", start_character=101, max_characters=100)
        self.assertIn("SECOND-PAGE", second)
        self.assertNotIn("start_character=", second)

    def test_rejects_unsafe_or_malformed_inputs(self) -> None:
        for value in ("file:///etc/passwd", "http://user:pw@example.com", "http://x:bad"):
            with self.subTest(value=value), self.assertRaises(WebFetchError):
                fetch_url(value)
        with self.assertRaises(WebFetchError):
            fetch_url(self.base, timeout_seconds=True)  # type: ignore[arg-type]


class WebSearchTests(unittest.TestCase):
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

    def test_parses_results_and_decodes_redirect_targets(self) -> None:
        endpoint = self.base + "/search"
        with patch("evolving_agent.web._SEARCH_ENDPOINT", endpoint):
            results = web_search("release notes", max_results=5)
        self.assertEqual(
            [
                SearchResult(
                    title="Example & Guide",
                    url="https://example.com/guide",
                    snippet="A useful current reference.",
                ),
                SearchResult(
                    title="Direct news",
                    url="https://direct.example/news",
                    snippet="Latest details.",
                ),
            ],
            results,
        )

    def test_falls_back_when_primary_has_no_recognizable_results(self) -> None:
        with (
            patch("evolving_agent.web._SEARCH_ENDPOINT", self.base + "/empty"),
            patch("evolving_agent.web._FALLBACK_SEARCH_ENDPOINT", self.base + "/search"),
        ):
            results = web_search("fallback topic", max_results=1)
        self.assertEqual(1, len(results))
        self.assertEqual("Example & Guide", results[0].title)

    def test_reports_each_backend_when_all_fail(self) -> None:
        with (
            patch("evolving_agent.web._SEARCH_ENDPOINT", self.base + "/empty"),
            patch("evolving_agent.web._FALLBACK_SEARCH_ENDPOINT", self.base + "/missing"),
            self.assertRaisesRegex(WebFetchError, "all search backends failed") as raised,
        ):
            web_search("unavailable topic")
        self.assertIn("/empty", str(raised.exception))
        self.assertIn("/missing", str(raised.exception))

    def test_rejects_invalid_arguments(self) -> None:
        for query in ("", " ", "x" * 501):
            with self.subTest(query=query[:10]), self.assertRaises(WebFetchError):
                web_search(query)
        with self.assertRaises(WebFetchError):
            web_search("valid", max_results=True)  # type: ignore[arg-type]


class DownloadToolTests(unittest.TestCase):
    def test_tool_persists_binary_and_reports_integrity(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                workspace = Workspace(Path(temporary))
                tools = WorkspaceTools(workspace, CommandRunner(workspace))
                self.assertIn("download_url", {tool.name for tool in tools.definitions()})
                result = tools.call(
                    "download_url",
                    {
                        "url": f"http://127.0.0.1:{server.server_port}/binary",
                        "path": "assets/item.bin",
                    },
                )
                self.assertEqual((Path(temporary) / "assets/item.bin").read_bytes(), b"\x00\x01\x02")
                self.assertIn(hashlib.sha256(b"\x00\x01\x02").hexdigest(), result)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_tool_rejects_destination_before_network(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Workspace(Path(temporary))
            tools = WorkspaceTools(workspace, CommandRunner(workspace))
            with self.assertRaisesRegex(ToolFailureError, "inside the workspace"):
                tools.call(
                    "download_url",
                    {"url": "http://127.0.0.1:1/never", "path": "../escape"},
                )


class FetchToolTests(unittest.TestCase):
    def test_search_tool_is_published_formats_results_and_translates_failures(self) -> None:
        workspace = Workspace(Path("."))
        tools = WorkspaceTools(workspace, CommandRunner(Path(".")))
        definition = next(item for item in tools.definitions() if item.name == "web_search")
        self.assertEqual(["query"], definition.input_schema["required"])
        result = SearchResult("Title", "https://example.com", "Snippet")
        with patch("evolving_agent.tools.web_search", return_value=[result]) as mocked:
            output = tools.call("web_search", {"query": "topic", "max_results": 3})
        mocked.assert_called_once_with("topic", max_results=3, timeout_seconds=20)
        self.assertIn("1. Title", output)
        self.assertIn("URL: https://example.com", output)
        with patch("evolving_agent.tools.web_search", side_effect=WebFetchError("offline")):
            with self.assertRaisesRegex(ToolFailureError, "offline"):
                tools.call("web_search", {"query": "topic"})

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
