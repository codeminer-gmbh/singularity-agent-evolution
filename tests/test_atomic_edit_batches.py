"""Tests for all-preflighted, rollback-capable multi-file editing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import TextEdit, Workspace, WorkspaceError


class AtomicEditBatchTests(unittest.TestCase):
    """A failed coordinated refactor must not leave a partial source tree."""

    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        self.workspace.prepare()

    def _write(self, name: str, text: str) -> None:
        (self.root / name).write_text(text, encoding="utf-8")

    def test_applies_cross_file_and_sequential_same_file_edits(self) -> None:
        self._write("one.py", "old = 1\n")
        self._write("two.py", "from one import old\nprint(old)\n")

        result = self.workspace.replace_text_batch(
            [
                TextEdit("one.py", "old", "intermediate"),
                TextEdit("one.py", "intermediate", "answer"),
                TextEdit("two.py", "old", "answer", replace_all=True),
            ]
        )

        self.assertEqual((self.root / "one.py").read_text(), "answer = 1\n")
        self.assertEqual(
            (self.root / "two.py").read_text(),
            "from one import answer\nprint(answer)\n",
        )
        self.assertEqual(result.replacements, 4)
        self.assertEqual(result.files, (("one.py", 11), ("two.py", 37)))

    def test_stale_late_edit_changes_no_files(self) -> None:
        self._write("one.txt", "before")
        self._write("two.txt", "untouched")

        with self.assertRaisesRegex(WorkspaceError, "Edit 2.*not found"):
            self.workspace.replace_text_batch(
                [
                    TextEdit("one.txt", "before", "after"),
                    TextEdit("two.txt", "missing", "replacement"),
                ]
            )

        self.assertEqual((self.root / "one.txt").read_text(), "before")
        self.assertEqual((self.root / "two.txt").read_text(), "untouched")

    def test_ambiguous_edit_changes_no_files(self) -> None:
        self._write("one.txt", "x")
        self._write("two.txt", "twice twice")

        with self.assertRaisesRegex(WorkspaceError, "Edit 2.*2 times"):
            self.workspace.replace_text_batch(
                [TextEdit("one.txt", "x", "y"), TextEdit("two.txt", "twice", "once")]
            )

        self.assertEqual((self.root / "one.txt").read_text(), "x")

    def test_write_failure_rolls_back_files_already_committed(self) -> None:
        self._write("one.txt", "one old")
        self._write("two.txt", "two old")
        from evolving_agent import workspace as workspace_module

        real_replace = workspace_module._replace_text_atomically
        failed = False

        def fail_second(path: Path, payload: bytes) -> None:
            nonlocal failed
            if path.name == "two.txt" and not failed:
                failed = True
                raise OSError("simulated full disk")
            real_replace(path, payload)

        with patch.object(workspace_module, "_replace_text_atomically", fail_second):
            with self.assertRaisesRegex(WorkspaceError, "Earlier writes were rolled back"): 
                self.workspace.replace_text_batch(
                    [
                        TextEdit("one.txt", "old", "new"),
                        TextEdit("two.txt", "old", "new"),
                    ]
                )

        self.assertEqual((self.root / "one.txt").read_text(), "one old")
        self.assertEqual((self.root / "two.txt").read_text(), "two old")

    def test_tool_publishes_and_reports_a_batch(self) -> None:
        self._write("a.txt", "alpha")
        self._write("b.txt", "beta")
        tools = WorkspaceTools(self.workspace, CommandRunner(self.root))
        definitions = {definition.name: definition for definition in tools.definitions()}
        self.assertIn("edit_files", definitions)
        self.assertEqual(
            definitions["edit_files"].input_schema["required"], ["edits"]
        )

        output = tools.call(
            "edit_files",
            {
                "edits": [
                    {"path": "a.txt", "old_text": "alpha", "new_text": "A"},
                    {"path": "b.txt", "old_text": "beta", "new_text": "B"},
                ]
            },
        )
        self.assertIn("Applied 2 guarded edits across 2 files", output)
        self.assertEqual((self.root / "a.txt").read_text(), "A")
        self.assertEqual((self.root / "b.txt").read_text(), "B")

    def test_tool_rejects_empty_batches(self) -> None:
        tools = WorkspaceTools(self.workspace, CommandRunner(self.root))
        with self.assertRaisesRegex(ToolFailureError, "non-empty list"): 
            tools.call("edit_files", {"edits": []})


if __name__ == "__main__":
    unittest.main()
