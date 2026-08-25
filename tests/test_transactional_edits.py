"""Transactional multi-file edits prevent partially applied refactors."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import evolving_agent.workspace as workspace_module
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace, WorkspaceError


class TransactionalWorkspaceEditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        (self.root / "one.txt").write_text("alpha beta\n", encoding="utf-8")
        (self.root / "two.txt").write_text("gamma gamma\n", encoding="utf-8")

    def test_edits_multiple_files_and_sequences_edits_to_same_file(self) -> None:
        result = self.workspace.replace_texts(
            [
                ("one.txt", "alpha", "ALPHA", False),
                ("one.txt", "ALPHA beta", "finished", False),
                ("two.txt", "gamma", "delta", True),
            ]
        )

        self.assertEqual(result, (4, 2, len(b"finished\ndelta delta\n")))
        self.assertEqual((self.root / "one.txt").read_text(), "finished\n")
        self.assertEqual((self.root / "two.txt").read_text(), "delta delta\n")

    def test_stale_late_edit_changes_no_files(self) -> None:
        with self.assertRaisesRegex(WorkspaceError, "no files were changed"):
            self.workspace.replace_texts(
                [
                    ("one.txt", "alpha", "changed", False),
                    ("two.txt", "missing", "changed", False),
                ]
            )

        self.assertEqual((self.root / "one.txt").read_text(), "alpha beta\n")
        self.assertEqual((self.root / "two.txt").read_text(), "gamma gamma\n")

    def test_commit_failure_rolls_back_earlier_file(self) -> None:
        real_replace = workspace_module._replace_text_atomically
        calls = 0

        def fail_second(path: Path, content: bytes) -> int:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("disk refused second commit")
            return real_replace(path, content)

        with mock.patch.object(
            workspace_module, "_replace_text_atomically", side_effect=fail_second
        ):
            with self.assertRaisesRegex(WorkspaceError, "all files were restored"):
                self.workspace.replace_texts(
                    [
                        ("one.txt", "alpha", "changed", False),
                        ("two.txt", "gamma gamma", "changed", False),
                    ]
                )

        self.assertEqual(calls, 3)
        self.assertEqual((self.root / "one.txt").read_text(), "alpha beta\n")
        self.assertEqual((self.root / "two.txt").read_text(), "gamma gamma\n")


class TransactionalEditToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        (self.root / "a.txt").write_text("before\n", encoding="utf-8")
        self.tools = WorkspaceTools(self.workspace, mock.Mock())

    def test_tool_is_published_and_reports_transaction(self) -> None:
        definitions = {definition.name: definition for definition in self.tools.definitions()}
        self.assertIn("edit_files", definitions)
        self.assertEqual(definitions["edit_files"].input_schema["properties"]["edits"]["maxItems"], 50)

        report = self.tools.call(
            "edit_files",
            {"edits": [{"path": "a.txt", "old_text": "before", "new_text": "after"}]},
        )

        self.assertIn("as one transaction", report)
        self.assertEqual((self.root / "a.txt").read_text(), "after\n")

    def test_tool_rejects_malformed_nested_argument_with_index(self) -> None:
        with self.assertRaisesRegex(ToolFailureError, "Edit 1"):
            self.tools.call(
                "edit_files",
                {"edits": [{"path": "a.txt", "old_text": "before", "new_text": 3}]},
            )
        self.assertEqual((self.root / "a.txt").read_text(), "before\n")


if __name__ == "__main__":
    unittest.main()
