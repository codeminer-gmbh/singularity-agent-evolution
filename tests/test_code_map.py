import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class CodeMapToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "api.py").write_text(
            '''"""Public API."""
import os

MAX_RETRIES: int = 3
_private = 2

class Client:
    """Makes requests to the service."""
    timeout = 5

    def fetch(self, url: str, *, retry: bool = True) -> bytes:
        """Fetch one resource."""
        return b""

async def serve(port: int = 8000) -> None:
    """Start the server."""
    return None
''',
            encoding="utf-8",
        )
        (self.root / "pkg" / "broken.py").write_text("def nope(:\n", encoding="utf-8")
        (self.root / "other.py").write_text(
            "def helper(value):\n    return value\n", encoding="utf-8"
        )
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_extracts_signatures_docs_classes_and_public_constants(self) -> None:
        result = self.tools.call("code_map", {"path": "pkg/api.py"})

        self.assertIn('pkg/api.py:1: module api — Public API.', result)
        self.assertIn('pkg/api.py:4: constant MAX_RETRIES: int', result)
        self.assertIn('pkg/api.py:7-13: class Client — Makes requests to the service.', result)
        self.assertIn(
            'pkg/api.py:11-13: method Client.fetch(self, url: str, *, retry: bool=True) -> bytes — Fetch one resource.',
            result,
        )
        self.assertIn('pkg/api.py:15-17: async function serve(port: int=8000) -> None', result)
        self.assertNotIn("_private", result)
        self.assertNotIn("timeout", result)

    def test_scope_pattern_query_parse_warning_and_paging(self) -> None:
        filtered = self.tools.call(
            "code_map", {"path": "pkg", "pattern": "*.py", "query": "fetch"}
        )
        self.assertIn("Client.fetch", filtered)
        self.assertNotIn("MAX_RETRIES", filtered)
        self.assertIn("parse warning", filtered)

        first = self.tools.call("code_map", {"max_results": 2})
        self.assertIn("next_start=3", first)
        second = self.tools.call("code_map", {"max_results": 2, "start": 3})
        first_symbols = [line for line in first.splitlines() if not line.startswith("[")]
        second_symbols = [line for line in second.splitlines() if not line.startswith("[")]
        self.assertFalse(set(first_symbols) & set(second_symbols))

    def test_bad_inputs_and_non_python_file_are_actionable(self) -> None:
        (self.root / "notes.txt").write_text("hello", encoding="utf-8")
        empty = self.tools.call("code_map", {"path": "notes.txt"})
        self.assertIn("No matching Python symbols", empty)
        with self.assertRaisesRegex(ToolFailureError, "does not exist"):
            self.tools.call("code_map", {"path": "missing"})
        with self.assertRaisesRegex(ToolFailureError, "must not be blank"):
            self.tools.call("code_map", {"query": "  "})
        with self.assertRaisesRegex(ToolFailureError, "no greater than 500"):
            self.tools.call("code_map", {"max_results": 501})

    def test_definition_is_published_with_navigation_controls(self) -> None:
        definition = next(d for d in self.tools.definitions() if d.name == "code_map")
        self.assertEqual(
            set(definition.input_schema["properties"]),
            {"path", "pattern", "query", "start", "max_results"},
        )
        self.assertEqual(definition.input_schema["properties"]["max_results"]["maximum"], 500)


if __name__ == "__main__":
    unittest.main()
