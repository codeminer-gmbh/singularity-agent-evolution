"""Large workspaces remain fully navigable through the listing tool."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class PaginatedListingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = Workspace(self.root)
        self.workspace.prepare()
        self.tools = WorkspaceTools(self.workspace, CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_pages_reach_files_after_first_page(self) -> None:
        for number in range(7):
            self.workspace.write_text(f"src/file-{number}.txt", str(number))

        first = self.tools.call("list_files", {"path": "src", "limit": 3})
        second = self.tools.call(
            "list_files", {"path": "src", "limit": 3, "offset": 3}
        )
        final = self.tools.call(
            "list_files", {"path": "src", "limit": 3, "offset": 6}
        )

        self.assertIn("src/file-0.txt", first)
        self.assertIn("next_offset: 3", first)
        self.assertNotIn("src/file-3.txt", first)
        self.assertIn("src/file-3.txt", second)
        self.assertIn("next_offset: 6", second)
        self.assertIn("src/file-6.txt", final)
        self.assertIn("[end of listing]", final)

    def test_subtree_listing_does_not_spend_page_on_other_directories(self) -> None:
        for number in range(5):
            self.workspace.write_text(f"early/{number}.txt", "early")
        self.workspace.write_text("late/important.py", "important = True")

        output = self.tools.call("list_files", {"path": "late", "limit": 1})

        self.assertIn("late/important.py", output)
        self.assertNotIn("early/", output)

    def test_offset_validation_rejects_bool_and_negative_values(self) -> None:
        for value in (-1, True):
            with self.subTest(value=value), self.assertRaises(ToolFailureError):
                self.tools.call("list_files", {"offset": value})

    def test_schema_advertises_navigation_arguments(self) -> None:
        definition = next(
            item for item in self.tools.definitions() if item.name == "list_files"
        )

        self.assertEqual(
            set(definition.input_schema["properties"]), {"path", "offset", "limit"}
        )


if __name__ == "__main__":
    unittest.main()
