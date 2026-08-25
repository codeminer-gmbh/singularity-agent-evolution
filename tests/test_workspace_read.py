from pathlib import Path
import tempfile
import unittest
from unittest import mock

from evolving_agent.workspace import Workspace


class BoundedWorkspaceReadTests(unittest.TestCase):
    def test_read_text_reads_only_bounded_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "large.txt")
            path.write_bytes(b"abcdefghij")
            workspace = Workspace(Path(root))

            # Guard the implementation detail that makes the advertised bound
            # real: Path.read_bytes() eagerly allocates the whole file.
            with mock.patch.object(
                Path, "read_bytes", side_effect=AssertionError("unbounded read")
            ):
                result = workspace.read_text("large.txt", max_bytes=4)

            self.assertEqual(result, "abcd\n... [truncated at 4 bytes]")

    def test_read_text_does_not_mark_exact_bound_as_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            Path(root, "exact.txt").write_text("abcd")
            workspace = Workspace(Path(root))

            self.assertEqual(workspace.read_text("exact.txt", max_bytes=4), "abcd")


if __name__ == "__main__":
    unittest.main()
