"""Tests for transactional multi-file exact-text edits."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import ExactTextEdit, Workspace, WorkspaceError
import evolving_agent.workspace as workspace_module


class AtomicBatchEditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_cross_file_batch_applies_after_complete_preflight(self) -> None:
        (self.root / "a.txt").write_text("alpha\n", encoding="utf-8")
        (self.root / "b.txt").write_text("beta\n", encoding="utf-8")

        results = self.workspace.apply_text_edits(
            [
                ExactTextEdit("a.txt", "alpha", "ALPHA"),
                ExactTextEdit("b.txt", "beta", "BETA"),
            ]
        )

        self.assertEqual((self.root / "a.txt").read_text(), "ALPHA\n")
        self.assertEqual((self.root / "b.txt").read_text(), "BETA\n")
        self.assertEqual([result.replacements for result in results], [1, 1])

    def test_stale_later_edit_changes_nothing(self) -> None:
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        (self.root / "b.txt").write_text("beta", encoding="utf-8")

        with self.assertRaisesRegex(WorkspaceError, "Edit 2.*no files were changed"):
            self.workspace.apply_text_edits(
                [
                    ExactTextEdit("a.txt", "alpha", "changed"),
                    ExactTextEdit("b.txt", "missing", "changed"),
                ]
            )

        self.assertEqual((self.root / "a.txt").read_text(), "alpha")
        self.assertEqual((self.root / "b.txt").read_text(), "beta")

    def test_same_file_edits_are_ordered_in_memory(self) -> None:
        (self.root / "one.txt").write_text("first second", encoding="utf-8")
        self.workspace.apply_text_edits(
            [
                ExactTextEdit("one.txt", "first", "new"),
                ExactTextEdit("one.txt", "new second", "done"),
            ]
        )
        self.assertEqual((self.root / "one.txt").read_text(), "done")

    def test_commit_failure_rolls_back_earlier_file(self) -> None:
        (self.root / "a.txt").write_text("alpha", encoding="utf-8")
        (self.root / "b.txt").write_text("beta", encoding="utf-8")
        real_replace = workspace_module._replace_text_atomically
        calls = 0

        def fail_second(path: Path, content: bytes) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated full disk")
            real_replace(path, content)

        with patch("evolving_agent.workspace._replace_text_atomically", side_effect=fail_second):
            with self.assertRaisesRegex(WorkspaceError, "rolled back"):
                self.workspace.apply_text_edits(
                    [
                        ExactTextEdit("a.txt", "alpha", "ALPHA"),
                        ExactTextEdit("b.txt", "beta", "BETA"),
                    ]
                )

        self.assertEqual((self.root / "a.txt").read_text(), "alpha")
        self.assertEqual((self.root / "b.txt").read_text(), "beta")

    def test_tool_validates_and_reports_batch(self) -> None:
        (self.root / "one.txt").write_text("old old", encoding="utf-8")
        tools = WorkspaceTools(self.workspace, CommandRunner(self.root))
        output = tools.call(
            "apply_edits",
            {
                "edits": [
                    {
                        "path": "one.txt",
                        "old_text": "old",
                        "new_text": "new",
                        "replace_all": True,
                    }
                ]
            },
        )
        self.assertIn("Applied 1 edits across 1 file", output)
        self.assertIn("replaced 2 occurrences", output)
        self.assertEqual((self.root / "one.txt").read_text(), "new new")

    def test_tool_rejects_empty_batch(self) -> None:
        tools = WorkspaceTools(self.workspace, CommandRunner(self.root))
        with self.assertRaisesRegex(ToolFailureError, "non-empty"):
            tools.call("apply_edits", {"edits": []})


if __name__ == "__main__":
    unittest.main()
