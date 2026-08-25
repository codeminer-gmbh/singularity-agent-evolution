"""Regression tests for bounded observations that retain final diagnostics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner, _bounded_text
from evolving_agent.session import _OBSERVATION_LIMIT, _truncate


class BoundedTextTests(unittest.TestCase):
    def test_short_text_is_unchanged(self) -> None:
        self.assertEqual(_bounded_text("small result", 20), "small result")
        self.assertEqual(_truncate("small result"), "small result")

    def test_bounded_text_retains_head_and_tail(self) -> None:
        text = "BEGIN-" + ("middle" * 100) + "-FINAL-DIAGNOSTIC"

        bounded = _bounded_text(text, 80)

        self.assertTrue(bounded.startswith("BEGIN-"))
        self.assertTrue(bounded.endswith("-FINAL-DIAGNOSTIC"))
        self.assertIn("characters omitted", bounded)
        self.assertNotIn("middlemiddlemiddlemiddlemiddlemiddlemiddlemiddle", bounded)

    def test_tool_observation_retains_head_and_tail(self) -> None:
        text = "tool context\n" + ("x" * (_OBSERVATION_LIMIT * 2)) + "\nFINAL ANSWER"

        bounded = _truncate(text)

        self.assertTrue(bounded.startswith("tool context"))
        self.assertTrue(bounded.endswith("FINAL ANSWER"))
        self.assertIn("characters omitted", bounded)


class StreamingCommandCaptureTests(unittest.TestCase):
    def test_large_stream_retains_late_failure_diagnostic(self) -> None:
        runner = CommandRunner(Path("."), output_limit=120)
        script = (
            "import sys; "
            "sys.stdout.write('SETUP\\n' + 'noise-' * 1000 + "
            "'\\nFINAL FAILURE: expected 4, got 5\\n')"
        )

        result = runner.run([sys.executable, "-c", script])

        self.assertEqual(result.exit_code, 0)
        self.assertTrue(result.stdout.startswith("SETUP"))
        self.assertTrue(result.stdout.endswith("FINAL FAILURE: expected 4, got 5\n"))
        self.assertIn("characters omitted", result.stdout)
        self.assertLess(len(result.stdout), 250)

    def test_large_stderr_retains_traceback_ending(self) -> None:
        runner = CommandRunner(Path("."), output_limit=100)
        script = (
            "import sys; "
            "sys.stderr.write('warning\\n' + 'detail-' * 500 + "
            "'\\nValueError: decisive ending\\n')"
        )

        result = runner.run([sys.executable, "-c", script])

        self.assertTrue(result.stderr.startswith("warning"))
        self.assertTrue(result.stderr.endswith("ValueError: decisive ending\n"))
        self.assertIn("characters omitted", result.stderr)


if __name__ == "__main__":
    unittest.main()
