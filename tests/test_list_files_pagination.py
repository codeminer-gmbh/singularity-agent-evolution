"""Coverage for filtered, resumable workspace discovery."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class ListEntriesTests(unittest.TestCase):
    def test_pages_reach_files_beyond_first_page_without_overlap(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(7):
                (root / f"file-{index}.txt").write_text(str(index), encoding="utf-8")
            workspace = Workspace(root)

            first = workspace.list_entries(limit=3)
            second = workspace.list_entries(offset=3, limit=3)
            third = workspace.list_entries(offset=6, limit=3)

            self.assertEqual(3, len(first.entries))
            self.assertTrue(first.has_more)
            self.assertEqual(3, len(second.entries))
            self.assertTrue(second.has_more)
            self.assertEqual(1, len(third.entries))
            self.assertFalse(third.has_more)
            names = [
                entry.relative_path
                for report in (first, second, third)
                for entry in report.entries
            ]
            self.assertEqual(7, len(set(names)))
            self.assertEqual({f"file-{index}.txt" for index in range(7)}, set(names))

    def test_path_and_pattern_filter_before_offset(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "tests").mkdir()
            (root / "src" / "a.py").write_text("", encoding="utf-8")
            (root / "src" / "b.txt").write_text("", encoding="utf-8")
            (root / "tests" / "test_a.py").write_text("", encoding="utf-8")
            workspace = Workspace(root)

            report = workspace.list_entries(relative_path="src", pattern="*.py")
            self.assertEqual(["src/a.py"], [e.relative_path for e in report.entries])
            all_python = workspace.list_entries(pattern="*.py", offset=1)
            self.assertEqual(
                ["tests/test_a.py"], [e.relative_path for e in all_python.entries]
            )


class ListFilesToolTests(unittest.TestCase):
    def _tools(self, root: Path) -> WorkspaceTools:
        # Listing does not use its command runner dependency.
        return WorkspaceTools(Workspace(root), commands=None)  # type: ignore[arg-type]

    def test_tool_returns_actionable_continuation(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(5):
                (root / f"{index}.txt").write_text("x", encoding="utf-8")
            tools = self._tools(root)

            first = tools.call("list_files", {"limit": 2})
            self.assertIn("continue with offset=2", first)
            second = tools.call("list_files", {"limit": 2, "offset": 2})
            self.assertIn("continue with offset=4", second)
            last = tools.call("list_files", {"limit": 2, "offset": 4})
            self.assertIn("end of listing", last)

    def test_tool_validates_pagination_types(self) -> None:
        with TemporaryDirectory() as directory:
            tools = self._tools(Path(directory))
            with self.assertRaises(ToolFailureError):
                tools.call("list_files", {"offset": True})
            with self.assertRaises(ToolFailureError):
                tools.call("list_files", {"limit": 501})


if __name__ == "__main__":
    unittest.main()
