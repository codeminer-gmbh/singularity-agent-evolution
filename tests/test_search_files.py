import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class SearchFilesToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "src").mkdir()
        (self.root / "notes.txt").write_text(
            "Alpha one\nalpha two\nno match\nALPHA three\n", encoding="utf-8"
        )
        (self.root / "src" / "module.py").write_text(
            "def first():\n    return 10\ndef second_name():\n    return 20\n",
            encoding="utf-8",
        )
        (self.root / "src" / "ignored.md").write_text(
            "def markdown():\n", encoding="utf-8"
        )
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_literal_default_remains_case_sensitive_and_reports_column(self) -> None:
        result = self.tools.call("search_files", {"query": "Alpha"})

        self.assertIn("notes.txt:1:1: Alpha one", result)
        self.assertNotIn("alpha two", result)
        self.assertIn("end of results", result)

    def test_regex_case_folding_and_path_pattern_compose(self) -> None:
        result = self.tools.call(
            "search_files",
            {
                "query": r"def\s+[a-z_]+\(",
                "regex": True,
                "case_sensitive": False,
                "path_pattern": "*.py",
            },
        )

        self.assertIn("src/module.py:1:1: def first():", result)
        self.assertIn("src/module.py:3:1: def second_name():", result)
        self.assertNotIn("markdown", result)
        self.assertIn("searched 1 files", result)

    def test_matching_line_pagination_has_explicit_continuation(self) -> None:
        first = self.tools.call(
            "search_files",
            {
                "query": "alpha",
                "case_sensitive": False,
                "max_results": 2,
            },
        )
        self.assertIn("notes.txt:1:1: Alpha one", first)
        self.assertIn("notes.txt:2:1: alpha two", first)
        self.assertIn("next_start=3", first)

        second = self.tools.call(
            "search_files",
            {
                "query": "alpha",
                "case_sensitive": False,
                "max_results": 2,
                "start": 3,
            },
        )
        self.assertIn("notes.txt:4:1: ALPHA three", second)
        self.assertNotIn("next_start", second)
        self.assertIn("end of results", second)

    def test_invalid_regex_and_navigation_arguments_are_actionable(self) -> None:
        with self.assertRaisesRegex(ToolFailureError, "regular expression"):
            self.tools.call("search_files", {"query": "[", "regex": True})
        with self.assertRaisesRegex(ToolFailureError, "path_pattern.*non-blank"):
            self.tools.call("search_files", {"query": "x", "path_pattern": " "})
        with self.assertRaisesRegex(ToolFailureError, "no greater than 200"):
            self.tools.call("search_files", {"query": "x", "max_results": 201})

    def test_definition_publishes_advanced_search_controls(self) -> None:
        definition = next(
            definition
            for definition in self.tools.definitions()
            if definition.name == "search_files"
        )
        properties = definition.input_schema["properties"]
        self.assertEqual(
            set(properties),
            {
                "query",
                "path",
                "case_sensitive",
                "regex",
                "path_pattern",
                "start",
                "max_results",
            },
        )
        self.assertEqual(properties["max_results"]["maximum"], 200)
        self.assertEqual(properties["query"]["minLength"], 1)


if __name__ == "__main__":
    unittest.main()
