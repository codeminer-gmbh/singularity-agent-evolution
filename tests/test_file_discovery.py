"""Tests for scalable, filtered workspace discovery and text search."""

import os
import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace, WorkspaceError


class FileDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        self.tools = WorkspaceTools(self.workspace, CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_filtered_listing_supports_directory_file_and_recursive_glob(self) -> None:
        (self.root / "src" / "nested").mkdir(parents=True)
        (self.root / "src" / "main.py").write_text("main", encoding="utf-8")
        (self.root / "src" / "nested" / "util.py").write_text("util", encoding="utf-8")
        (self.root / "src" / "notes.txt").write_text("notes", encoding="utf-8")

        output = self.tools.call(
            "list_files", {"path": "src", "pattern": "**/*.py"}
        )
        self.assertEqual(
            output,
            "src/main.py (4 bytes)\nsrc/nested/util.py (4 bytes)",
        )
        self.assertEqual(
            self.tools.call("list_files", {"path": "src/notes.txt"}),
            "src/notes.txt (5 bytes)",
        )

    def test_listing_result_limit_stops_scan_and_reports_bounding(self) -> None:
        for index in range(5):
            (self.root / f"{index}.txt").write_text("x", encoding="utf-8")

        report = self.workspace.find_entries(max_results=2)
        self.assertEqual([entry.relative_path for entry in report.entries], ["0.txt", "1.txt"])
        self.assertTrue(report.truncated)
        self.assertEqual(report.files_scanned, 2)
        output = self.tools.call("list_files", {"max_results": 2})
        self.assertIn("results bounded after scanning 2 files", output)
        self.assertNotIn("2.txt", output)

    def test_search_filters_files_and_honors_caller_result_limit(self) -> None:
        (self.root / "src").mkdir()
        (self.root / "src" / "a.py").write_text("needle one\nneedle two\n", encoding="utf-8")
        (self.root / "src" / "b.txt").write_text("needle ignored\n", encoding="utf-8")
        (self.root / "root.py").write_text("needle root\n", encoding="utf-8")

        report = self.workspace.search_text(
            "needle", file_pattern="**/*.py", max_matches=1
        )
        self.assertEqual(len(report.matches), 1)
        self.assertEqual(report.matches[0].relative_path, "root.py")
        self.assertTrue(report.truncated)
        output = self.tools.call(
            "search_files",
            {"query": "needle", "path": "src", "file_pattern": "**/*.py", "max_results": 1},
        )
        self.assertIn("src/a.py:1: needle one", output)
        self.assertNotIn("b.txt", output)
        self.assertIn("results truncated", output)

    def test_discovery_rejects_escape_and_symlinks(self) -> None:
        outside = Path(self.temporary.name).parent / "discovery-outside.txt"
        outside.write_text("outside", encoding="utf-8")
        try:
            with self.assertRaises(WorkspaceError):
                self.workspace.find_entries(relative_path="../discovery-outside.txt")
            if hasattr(os, "symlink"):
                os.symlink(outside, self.root / "link.txt")
                with self.assertRaises(WorkspaceError):
                    self.workspace.find_entries(relative_path="link.txt")
        finally:
            outside.unlink(missing_ok=True)

    def test_tool_rejects_bad_limits_and_patterns(self) -> None:
        with self.assertRaisesRegex(ToolFailureError, "positive integer"):
            self.tools.call("list_files", {"max_results": True})
        with self.assertRaisesRegex(ToolFailureError, "non-blank"):
            self.tools.call("search_files", {"query": "x", "file_pattern": " "})


if __name__ == "__main__":
    unittest.main()
