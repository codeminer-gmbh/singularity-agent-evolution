"""Tests for strict, transactional unified-diff application."""

import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.patches import PatchError, prepare_unified_diff
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class UnifiedPatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        self.tools = WorkspaceTools(self.workspace, CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_git_style_multi_file_patch_commits_all_hunks(self) -> None:
        (self.root / "a.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
        (self.root / "b name.txt").write_text("red\nblue\n", encoding="utf-8")
        diff = """diff --git a/a.txt b/a.txt
index 111..222 100644
--- a/a.txt
+++ b/a.txt
@@ -1,2 +1,2 @@
 one
-two
+TWO
@@ -4 +4 @@
-four
+FOUR
diff --git a/b name.txt b/b name.txt
--- a/b name.txt
+++ b/b name.txt
@@ -1,2 +1,2 @@
-red
+green
 blue
"""

        result = self.tools.call("apply_patch", {"patch": diff})

        self.assertIn("Applied 3 hunks across 2 files", result)
        self.assertEqual((self.root / "a.txt").read_text(), "one\nTWO\nthree\nFOUR\n")
        self.assertEqual((self.root / "b name.txt").read_text(), "green\nblue\n")

    def test_all_files_remain_unchanged_when_later_hunk_is_stale(self) -> None:
        (self.root / "a.txt").write_text("alpha\n", encoding="utf-8")
        (self.root / "b.txt").write_text("actual\n", encoding="utf-8")
        diff = """--- a/a.txt
+++ b/a.txt
@@ -1 +1 @@
-alpha
+ALPHA
--- a/b.txt
+++ b/b.txt
@@ -1 +1 @@
-expected
+changed
"""

        with self.assertRaisesRegex(ToolFailureError, "does not match.*no files"):
            self.tools.call("apply_patch", {"patch": diff})

        self.assertEqual((self.root / "a.txt").read_text(), "alpha\n")
        self.assertEqual((self.root / "b.txt").read_text(), "actual\n")

    def test_repeated_file_sections_are_applied_in_patch_order(self) -> None:
        (self.root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
        diff = """--- a/a.txt
+++ b/a.txt
@@ -1 +1 @@
-one
+ONE
--- a/a.txt
+++ b/a.txt
@@ -2 +2 @@
-two
+TWO
"""

        result = self.tools.call("apply_patch", {"patch": diff})

        self.assertIn("Applied 2 hunks across 1 file", result)
        self.assertEqual((self.root / "a.txt").read_text(), "ONE\nTWO\n")

    def test_stale_repeated_section_does_not_commit_earlier_section(self) -> None:
        (self.root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
        diff = """--- a/a.txt
+++ b/a.txt
@@ -1 +1 @@
-one
+ONE
--- a/a.txt
+++ b/a.txt
@@ -2 +2 @@
-stale
+TWO
"""

        with self.assertRaisesRegex(ToolFailureError, "does not match.*no files"):
            self.tools.call("apply_patch", {"patch": diff})

        self.assertEqual((self.root / "a.txt").read_text(), "one\ntwo\n")

    def test_removed_content_that_resembles_file_header_is_parsed(self) -> None:
        (self.root / "odd.txt").write_text("-- old header\nnext\n", encoding="utf-8")
        diff = """--- a/odd.txt
+++ b/odd.txt
@@ -1,2 +1,2 @@
--- old header
+++ replacement
 next
"""
        self.tools.call("apply_patch", {"patch": diff})
        self.assertEqual(
            (self.root / "odd.txt").read_text(), "++ replacement\nnext\n"
        )

    def test_insert_only_hunk_uses_unified_zero_range_position(self) -> None:
        (self.root / "one.txt").write_text("first\nthird\n", encoding="utf-8")
        diff = """--- a/one.txt
+++ b/one.txt
@@ -1,0 +2 @@
+second
"""
        self.tools.call("apply_patch", {"patch": diff})
        self.assertEqual((self.root / "one.txt").read_text(), "first\nsecond\nthird\n")

    def test_no_newline_marker_preserves_unterminated_result(self) -> None:
        (self.root / "one.txt").write_text("old", encoding="utf-8")
        diff = """--- a/one.txt
+++ b/one.txt
@@ -1 +1 @@
-old
\\ No newline at end of file
+new
\\ No newline at end of file
"""
        self.tools.call("apply_patch", {"patch": diff})
        self.assertEqual((self.root / "one.txt").read_bytes(), b"new")

    def test_inconsistent_new_line_number_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchError, "inconsistent new line"):
            prepare_unified_diff(
                "--- a/x\n+++ b/x\n@@ -1 +9 @@\n-old\n+new\n",
                lambda _path: "old\n",
            )

    def test_creation_and_traversal_are_refused(self) -> None:
        creation = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+new\n"
        with self.assertRaisesRegex(ToolFailureError, "creation and deletion"):
            self.tools.call("apply_patch", {"patch": creation})

        traversal = "--- a/../outside\n+++ b/../outside\n@@ -1 +1 @@\n-x\n+y\n"
        with self.assertRaisesRegex(ToolFailureError, "stays inside the workspace"):
            self.tools.call("apply_patch", {"patch": traversal})


if __name__ == "__main__":
    unittest.main()
