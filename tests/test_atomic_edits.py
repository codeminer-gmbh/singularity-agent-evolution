"""Tests for transactional multi-file exact-text edits."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace, WorkspaceError


class AtomicWorkspaceEditTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name)
        self.workspace = Workspace(self.root)
        self.tools = WorkspaceTools(self.workspace, CommandRunner(self.root))

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_edits_multiple_files_and_publishes_tool(self) -> None:
        (self.root / "one.txt").write_text("alpha\n", encoding="utf-8")
        (self.root / "two.txt").write_text("beta\n", encoding="utf-8")

        result = self.tools.call(
            "edit_files",
            {"edits": [
                {"path": "one.txt", "old_text": "alpha", "new_text": "A"},
                {"path": "two.txt", "old_text": "beta", "new_text": "B"},
            ]},
        )

        self.assertEqual((self.root / "one.txt").read_text(), "A\n")
        self.assertEqual((self.root / "two.txt").read_text(), "B\n")
        self.assertIn("2 file(s) atomically", result)
        definition = next(item for item in self.tools.definitions() if item.name == "edit_files")
        self.assertEqual(definition.input_schema["properties"]["edits"]["maxItems"], 50)

    def test_stale_later_edit_leaves_every_file_unchanged(self) -> None:
        (self.root / "one.txt").write_text("alpha", encoding="utf-8")
        (self.root / "two.txt").write_text("beta", encoding="utf-8")

        with self.assertRaises(ToolFailureError):
            self.tools.call(
                "edit_files",
                {"edits": [
                    {"path": "one.txt", "old_text": "alpha", "new_text": "changed"},
                    {"path": "two.txt", "old_text": "missing", "new_text": "changed"},
                ]},
            )

        self.assertEqual((self.root / "one.txt").read_text(), "alpha")
        self.assertEqual((self.root / "two.txt").read_text(), "beta")

    def test_same_file_edits_are_applied_in_order(self) -> None:
        (self.root / "one.txt").write_text("alpha beta", encoding="utf-8")

        self.tools.call(
            "edit_files",
            {"edits": [
                {"path": "one.txt", "old_text": "alpha", "new_text": "gamma"},
                {"path": "one.txt", "old_text": "gamma beta", "new_text": "done"},
            ]},
        )

        self.assertEqual((self.root / "one.txt").read_text(), "done")

    def test_commit_failure_rolls_back_already_written_files(self) -> None:
        (self.root / "one.txt").write_text("alpha", encoding="utf-8")
        (self.root / "two.txt").write_text("beta", encoding="utf-8")
        real_atomic_write = self.workspace._atomic_write
        writes = 0

        def fail_second_commit(target: Path, payload: bytes) -> None:
            nonlocal writes
            writes += 1
            if writes == 2:
                raise WorkspaceError("injected commit failure")
            real_atomic_write(target, payload)

        with patch.object(self.workspace, "_atomic_write", side_effect=fail_second_commit):
            with self.assertRaisesRegex(WorkspaceError, "rolled back"):
                self.workspace.edit_texts(
                    (
                        self._replacement("one.txt", "alpha", "A"),
                        self._replacement("two.txt", "beta", "B"),
                    )
                )

        self.assertEqual((self.root / "one.txt").read_text(), "alpha")
        self.assertEqual((self.root / "two.txt").read_text(), "beta")

    @staticmethod
    def _replacement(path: str, old_text: str, new_text: str):
        # Local import keeps the public tool path prominent in the other tests.
        from evolving_agent.workspace import TextReplacement

        return TextReplacement(path, old_text, new_text)

    def test_ambiguous_edit_is_rejected_without_writes(self) -> None:
        (self.root / "one.txt").write_text("x x", encoding="utf-8")
        (self.root / "two.txt").write_text("y", encoding="utf-8")

        with self.assertRaisesRegex(ToolFailureError, "2 times"):
            self.tools.call(
                "edit_files",
                {"edits": [
                    {"path": "two.txt", "old_text": "y", "new_text": "z"},
                    {"path": "one.txt", "old_text": "x", "new_text": "q"},
                ]},
            )

        self.assertEqual((self.root / "one.txt").read_text(), "x x")
        self.assertEqual((self.root / "two.txt").read_text(), "y")


if __name__ == "__main__":
    unittest.main()
