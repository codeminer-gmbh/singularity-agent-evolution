from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import WorkspaceTools
from evolving_agent.workspace import Workspace, WorkspaceError
import evolving_agent.workspace as workspace_module


class BatchWorkspaceEditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        (self.root / "one.txt").write_text("alpha beta beta\n", encoding="utf-8")
        (self.root / "two.txt").write_text("gamma\n", encoding="utf-8")

    def test_applies_ordered_edits_across_files(self) -> None:
        report = self.workspace.replace_text_batch(
            (
                ("one.txt", "alpha", "ALPHA", False),
                ("./one.txt", "beta", "BETA", True),
                ("two.txt", "gamma", "done", False),
                ("two.txt", "done", "DONE", False),
            )
        )

        self.assertEqual((2, 5, len("ALPHA BETA BETA\nDONE\n")), report)
        self.assertEqual("ALPHA BETA BETA\n", (self.root / "one.txt").read_text())
        self.assertEqual("DONE\n", (self.root / "two.txt").read_text())

    def test_preflight_failure_changes_nothing(self) -> None:
        with self.assertRaisesRegex(WorkspaceError, "Edit 2.*no edits were applied"):
            self.workspace.replace_text_batch(
                (
                    ("one.txt", "alpha", "changed", False),
                    ("two.txt", "missing", "changed", False),
                )
            )

        self.assertEqual("alpha beta beta\n", (self.root / "one.txt").read_text())
        self.assertEqual("gamma\n", (self.root / "two.txt").read_text())

    def test_commit_failure_rolls_back_prior_files(self) -> None:
        real_replace = workspace_module._replace_text_atomically
        calls = 0

        def fail_second(path: Path, content: bytes) -> int:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated disk failure")
            return real_replace(path, content)

        with patch.object(workspace_module, "_replace_text_atomically", fail_second):
            with self.assertRaisesRegex(WorkspaceError, "could not be committed"):
                self.workspace.replace_text_batch(
                    (
                        ("one.txt", "alpha", "changed", False),
                        ("two.txt", "gamma", "changed", False),
                    )
                )

        self.assertEqual("alpha beta beta\n", (self.root / "one.txt").read_text())
        self.assertEqual("gamma\n", (self.root / "two.txt").read_text())


class ApplyEditsToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "sample.txt").write_text("old old\n", encoding="utf-8")
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def test_is_published_and_invokable(self) -> None:
        definition = next(item for item in self.tools.definitions() if item.name == "apply_edits")
        self.assertEqual(["edits"], definition.input_schema["required"])

        result = self.tools.call(
            "apply_edits",
            {
                "edits": [
                    {
                        "path": "sample.txt",
                        "old_text": "old",
                        "new_text": "new",
                        "replace_all": True,
                    }
                ]
            },
        )
        self.assertIn("2 replacements", result)
        self.assertEqual("new new\n", (self.root / "sample.txt").read_text())

    def test_rejects_bad_edit_shape_without_writing(self) -> None:
        result = self.tools.call(
            "apply_edits",
            {
                "edits": [
                    {
                        "path": "sample.txt",
                        "old_text": "old",
                        "new_text": "new",
                        "unexpected": 1,
                    }
                ]
            },
        )
        self.assertIn("unknown field", result)
        self.assertEqual("old old\n", (self.root / "sample.txt").read_text())


if __name__ == "__main__":
    unittest.main()
