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
        (self.root / "docs").mkdir()
        (self.root / "src" / "alpha.py").write_text(
            "first TODO\nvalue = 123\nlast todo\n", encoding="utf-8"
        )
        (self.root / "src" / "beta.py").write_text(
            "TODO beta\nvalue = 456\n", encoding="utf-8"
        )
        (self.root / "docs" / "notes.txt").write_text(
            "TODO prose\nvalue = 789\n", encoding="utf-8"
        )
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_literal_default_reports_line_and_column(self) -> None:
        result = self.tools.call("search_files", {"query": "TODO", "path": "src"})

        self.assertIn("src/alpha.py:1:7: first TODO", result)
        self.assertIn("src/beta.py:1:1: TODO beta", result)
        self.assertNotIn("last todo", result)
        self.assertIn("end of results", result)

    def test_regex_case_and_path_filter_compose(self) -> None:
        result = self.tools.call(
            "search_files",
            {
                "query": r"todo|value\s*=\s*\d{3}",
                "regex": True,
                "case_sensitive": False,
                "path_pattern": "*.py",
            },
        )

        self.assertIn("src/alpha.py:3:6: last todo", result)
        self.assertIn("src/beta.py:2:1: value = 456", result)
        self.assertNotIn("docs/notes.txt", result)

    def test_pagination_has_stable_continuation_without_duplicates(self) -> None:
        first = self.tools.call(
            "search_files", {"query": "TODO", "case_sensitive": False, "max_results": 2}
        )
        self.assertIn("next_start=3", first)
        second = self.tools.call(
            "search_files",
            {"query": "TODO", "case_sensitive": False, "max_results": 2, "start": 3},
        )

        locations = [
            line.split(": ", 1)[0]
            for line in (first + "\n" + second).splitlines()
            if not line.startswith("[")
        ]
        self.assertEqual(len(locations), 4)
        self.assertEqual(len(set(locations)), 4)
        self.assertIn("end of results", second)

    def test_invalid_regex_and_arguments_are_actionable(self) -> None:
        with self.assertRaisesRegex(ToolFailureError, "Invalid search regular expression"):
            self.tools.call("search_files", {"query": "[", "regex": True})
        with self.assertRaisesRegex(ToolFailureError, "must not be blank"):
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


if __name__ == "__main__":
    unittest.main()
