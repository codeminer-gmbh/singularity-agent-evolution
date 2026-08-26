import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class WorkspaceDiffToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "edit.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
        (self.root / "delete.txt").write_text("departing\n", encoding="utf-8")
        (self.root / "binary.bin").write_bytes(b"\x00before")
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _make_changes(self) -> None:
        (self.root / "edit.txt").write_text("one\nTWO\nthree\n", encoding="utf-8")
        (self.root / "delete.txt").unlink()
        (self.root / "added.txt").write_text("new line\n", encoding="utf-8")
        (self.root / "binary.bin").write_bytes(b"\x00after")

    def test_unified_format_exposes_added_modified_and_deleted_content(self) -> None:
        self._make_changes()

        result = self.tools.call("workspace_diff", {"format": "unified"})

        self.assertIn("--- /dev/null\n+++ b/added.txt", result)
        self.assertIn("+new line", result)
        self.assertIn("--- a/delete.txt\n+++ /dev/null", result)
        self.assertIn("-departing", result)
        self.assertIn("--- a/edit.txt\n+++ b/edit.txt", result)
        self.assertIn("-two\n+TWO", result)
        self.assertIn("Binary, non-UTF-8, or oversized file changed: binary.bin", result)
        self.assertTrue(result.endswith("end of results]"))

    def test_context_zero_and_file_pagination_are_composable(self) -> None:
        self._make_changes()

        first = self.tools.call(
            "workspace_diff",
            {"format": "unified", "context_lines": 0, "max_results": 2},
        )
        second = self.tools.call(
            "workspace_diff",
            {"format": "unified", "context_lines": 0, "max_results": 2, "start": 3},
        )

        self.assertIn("next_start=3", first)
        self.assertIn("showing patches 3-4", second)
        self.assertNotIn(" one", second)
        self.assertIn("end of results", second)

    def test_summary_remains_the_default(self) -> None:
        (self.root / "edit.txt").write_text("changed\n", encoding="utf-8")

        result = self.tools.call("workspace_diff", {})

        self.assertIn("M edit.txt", result)
        self.assertNotIn("--- a/edit.txt", result)

    def test_empty_and_no_final_newline_files_are_explicit(self) -> None:
        (self.root / "empty.txt").write_text("", encoding="utf-8")
        (self.root / "edit.txt").write_text("replacement", encoding="utf-8")

        result = self.tools.call("workspace_diff", {"format": "unified"})

        self.assertIn("Empty UTF-8 file added: empty.txt", result)
        self.assertIn("\\ No newline at end of file", result)

    def test_invalid_rendering_arguments_are_actionable(self) -> None:
        for value in (None, {}, "patch"):
            with self.subTest(format=value):
                with self.assertRaisesRegex(ToolFailureError, "'format'"):
                    self.tools.call("workspace_diff", {"format": value})
        for value in (True, -1, 21, "3"):
            with self.subTest(context_lines=value):
                with self.assertRaisesRegex(ToolFailureError, "context_lines"):
                    self.tools.call("workspace_diff", {"context_lines": value})

    def test_definition_publishes_content_review_controls(self) -> None:
        definition = next(
            definition for definition in self.tools.definitions()
            if definition.name == "workspace_diff"
        )

        self.assertEqual(definition.input_schema["properties"]["format"]["enum"], ["summary", "unified"])
        self.assertEqual(definition.input_schema["properties"]["context_lines"]["maximum"], 20)


if __name__ == "__main__":
    unittest.main()
