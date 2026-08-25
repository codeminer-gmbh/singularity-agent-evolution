from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from evolving_agent.commands import CommandRunner


class CommandOutputCaptureTests(unittest.TestCase):
    def run_python(self, source: str, *, output_limit: int = 100):
        with tempfile.TemporaryDirectory() as directory:
            return CommandRunner(
                Path(directory), output_limit=output_limit,
                default_timeout_seconds=10, max_timeout_seconds=10,
            ).run([sys.executable, "-c", source])

    def test_short_output_is_preserved_exactly(self) -> None:
        result = self.run_python(
            "import sys; sys.stdout.write('hello'); sys.stderr.write('warning')"
        )
        self.assertEqual(0, result.exit_code)
        self.assertEqual("hello", result.stdout)
        self.assertEqual("warning", result.stderr)
        self.assertFalse(result.timed_out)

    def test_large_stream_keeps_beginning_and_end_with_omission_count(self) -> None:
        result = self.run_python(
            "import sys; sys.stdout.write('A'*100 + 'B'*100)", output_limit=100
        )
        self.assertEqual(0, result.exit_code)
        self.assertTrue(result.stdout.startswith("A" * 50))
        self.assertTrue(result.stdout.endswith("B" * 50))
        self.assertIn("100 characters omitted", result.stdout)
        self.assertNotIn("A" * 51, result.stdout)
        self.assertNotIn("B" * 51, result.stdout)

    def test_stdout_and_stderr_are_drained_concurrently(self) -> None:
        # Writing more than a pipe buffer to each stream would deadlock a
        # runner that waits before draining, or drains the streams serially.
        result = self.run_python(
            "import sys\n"
            "for _ in range(200):\n"
            " sys.stdout.write('o'*10000); sys.stdout.flush()\n"
            " sys.stderr.write('e'*10000); sys.stderr.flush()",
            output_limit=200,
        )
        self.assertEqual(0, result.exit_code)
        self.assertFalse(result.timed_out)
        self.assertIn("characters omitted", result.stdout)
        self.assertIn("characters omitted", result.stderr)
        self.assertTrue(result.stdout.startswith("o" * 100))
        self.assertTrue(result.stderr.endswith("e" * 100))


if __name__ == "__main__":
    unittest.main()
