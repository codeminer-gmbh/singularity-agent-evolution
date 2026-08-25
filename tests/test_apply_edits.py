"""Tests for transactional multi-file exact-text edits."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import TextEdit, Workspace, WorkspaceError


class WorkspaceBatchEditTests(unittest.TestCase):
    def test_stale_late_edit_changes_no_files(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.txt").write_text("first old\n", encoding="utf-8")
            (root / "two.txt").write_text("second old\n", encoding="utf-8")
            workspace = Workspace(root)

            with self.assertRaisesRegex(WorkspaceError, "no files were changed"):
                workspace.replace_texts(
                    [
                        TextEdit("one.txt", "old", "new"),
                        TextEdit("two.txt", "not present", "new"),
                    ]
                )

            self.assertEqual((root / "one.txt").read_text(), "first old\n")
            self.assertEqual((root / "two.txt").read_text(), "second old\n")

    def test_ordered_edits_share_one_in_memory_file(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "module.py").write_text("name = 'old'\n", encoding="utf-8")
            workspace = Workspace(root)

            results = workspace.replace_texts(
                [
                    TextEdit("module.py", "'old'", "'intermediate'"),
                    TextEdit("./module.py", "'intermediate'", "'final'"),
                ]
            )

            self.assertEqual([item.replacements for item in results], [1, 1])
            self.assertEqual((root / "module.py").read_text(), "name = 'final'\n")

    def test_ambiguous_edit_aborts_group(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.txt").write_text("x\n", encoding="utf-8")
            (root / "two.txt").write_text("y y\n", encoding="utf-8")

            with self.assertRaisesRegex(WorkspaceError, "occurs 2 times"):
                Workspace(root).replace_texts(
                    [TextEdit("one.txt", "x", "z"), TextEdit("two.txt", "y", "z")]
                )

            self.assertEqual((root / "one.txt").read_text(), "x\n")


class ApplyEditsToolTests(unittest.TestCase):
    def make_tools(self, root: Path) -> WorkspaceTools:
        return WorkspaceTools(Workspace(root), CommandRunner(root))

    def test_tool_is_published_and_applies_multiple_files(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("before a", encoding="utf-8")
            (root / "b.txt").write_text("before b", encoding="utf-8")
            tools = self.make_tools(root)

            self.assertIn("apply_edits", {item.name for item in tools.definitions()})
            answer = tools.call(
                "apply_edits",
                {
                    "edits": [
                        {"path": "a.txt", "old_text": "before", "new_text": "after"},
                        {"path": "b.txt", "old_text": "before", "new_text": "after"},
                    ]
                },
            )

            self.assertIn("2 guarded edits across 2 files", answer)
            self.assertEqual((root / "a.txt").read_text(), "after a")
            self.assertEqual((root / "b.txt").read_text(), "after b")

    def test_malformed_nested_edit_has_useful_index(self) -> None:
        with TemporaryDirectory() as directory:
            tools = self.make_tools(Path(directory))
            with self.assertRaisesRegex(ToolFailureError, "Edit 1.*old_text"):
                tools.call("apply_edits", {"edits": [{"path": "a", "new_text": "x"}]})


if __name__ == "__main__":
    unittest.main()
