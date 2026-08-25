"""Integration tests for contextual command execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


class CommandContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.tools = WorkspaceTools(Workspace(self.root), CommandRunner(self.root))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_cwd_stdin_and_environment_work_together(self) -> None:
        (self.root / "nested").mkdir()
        inherited_name = "EVOLVING_AGENT_COMMAND_INHERITED_TEST"
        previous = os.environ.get(inherited_name)
        os.environ[inherited_name] = "inherited"
        try:
            script = (
                "import json, os, pathlib, sys; "
                "print(json.dumps([pathlib.Path.cwd().name, sys.stdin.read(), "
                "os.environ['LOCAL_VALUE'], os.environ['%s']]))" % inherited_name
            )
            result = self.tools.call(
                "run_command",
                {
                    "command": ["python", "-c", script],
                    "cwd": "nested",
                    "stdin": "hello from stdin",
                    "environment": {"LOCAL_VALUE": "overlaid"},
                },
            )
        finally:
            if previous is None:
                os.environ.pop(inherited_name, None)
            else:
                os.environ[inherited_name] = previous
        payload = result.split("--- stdout ---\n", 1)[1].split("\n--- stderr ---", 1)[0]
        self.assertEqual(
            json.loads(payload),
            ["nested", "hello from stdin", "overlaid", "inherited"],
        )

    def test_invalid_context_is_rejected_without_starting(self) -> None:
        cases = (
            {"cwd": "missing"},
            {"stdin": None},
            {"environment": []},
            {"environment": {"BAD=NAME": "x"}},
            {"environment": {"GOOD": 1}},
        )
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(ToolFailureError):
                self.tools.call(
                    "run_command", {"command": ["python", "--version"], **extra}
                )

    def test_cwd_cannot_escape_workspace(self) -> None:
        with self.assertRaises(ToolFailureError):
            self.tools.call(
                "run_command", {"command": ["python", "--version"], "cwd": ".."}
            )


if __name__ == "__main__":
    unittest.main()
