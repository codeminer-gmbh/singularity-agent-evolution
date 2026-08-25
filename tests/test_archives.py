from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from evolving_agent.archives import ArchiveError, inspect_archive
from evolving_agent.commands import CommandRunner
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


def zip_package(parts: list[tuple[str, bytes]]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in parts:
            archive.writestr(name, value)
    return output.getvalue()


def tar_package(*, compressed: bool = False) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz" if compressed else "w") as archive:
        for name, value in (("src/main.py", b"print('hello')\n"), ("README.md", b"overview")):
            info = tarfile.TarInfo(name)
            info.size = len(value)
            archive.addfile(info, io.BytesIO(value))
        link = tarfile.TarInfo("latest")
        link.type = tarfile.SYMTYPE
        link.linkname = "src/main.py"
        archive.addfile(link)
    return output.getvalue()


class ArchiveInspectionTests(unittest.TestCase):
    def test_zip_listing_is_sorted_and_member_reads_are_paged(self) -> None:
        data = zip_package([("z.txt", b"last"), ("dir/a.txt", b"abcdefghij" * 20)])
        listing = inspect_archive(data, "sample.zip")
        self.assertIn("ZIP archive: 2 members", listing)
        self.assertLess(listing.index("dir/a.txt"), listing.index("z.txt"))
        page = inspect_archive(
            data, "sample.zip", member="dir/a.txt",
            start_character=2, max_characters=100,
        )
        self.assertIn("[characters 2-101 of 231]", page)
        self.assertIn("[more: call again with start_character=102]", page)

    def test_tar_gzip_lists_types_and_refuses_link_read(self) -> None:
        data = tar_package(compressed=True)
        listing = inspect_archive(data, "source.tar.gz")
        self.assertIn("src/main.py", listing)
        self.assertIn("latest", listing)
        self.assertIn("symlink", listing)
        self.assertIn("print('hello')", inspect_archive(
            data, "source.tar.gz", member="src/main.py"
        ))
        with self.assertRaisesRegex(ArchiveError, "regular file"):
            inspect_archive(data, "source.tar.gz", member="latest")

    def test_duplicate_member_names_are_rejected(self) -> None:
        data = zip_package([("same.txt", b"one"), ("same.txt", b"two")])
        with self.assertRaisesRegex(ArchiveError, "ambiguous read"):
            inspect_archive(data, "duplicate.zip", member="same.txt")

    def test_binary_member_and_missing_member_have_actionable_errors(self) -> None:
        data = zip_package([("image.bin", b"\x00\x01\x02")])
        with self.assertRaisesRegex(ArchiveError, "appears binary"):
            inspect_archive(data, "data.zip", member="image.bin")
        with self.assertRaisesRegex(ArchiveError, "no member named"):
            inspect_archive(data, "data.zip", member="missing")

    def test_declared_expansion_and_compressed_tar_expansion_are_bounded(self) -> None:
        data = zip_package([("large.txt", b"x")])
        with patch("evolving_agent.archives._MAX_TOTAL_DECLARED", 0):
            with self.assertRaisesRegex(ArchiveError, "declares"):
                inspect_archive(data, "large.zip")
        with patch("evolving_agent.archives._MAX_TAR_STREAM_BYTES", 100):
            with self.assertRaisesRegex(ArchiveError, "expands beyond"):
                inspect_archive(tar_package(compressed=True), "source.tar.gz")

    def test_invalid_archive_and_paging_errors(self) -> None:
        with self.assertRaisesRegex(ArchiveError, "not a supported"):
            inspect_archive(b"plain text", "notes.dat")
        data = zip_package([("a", b"short")])
        with self.assertRaisesRegex(ArchiveError, "beyond"):
            inspect_archive(data, "x.zip", member="a", start_character=100)


class ArchiveToolTests(unittest.TestCase):
    def test_tool_is_published_and_uses_workspace_containment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source.tar").write_bytes(tar_package())
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            definition = next(
                item for item in tools.definitions() if item.name == "inspect_archive"
            )
            self.assertEqual(["path"], definition.input_schema["required"])
            self.assertIn("README.md", tools.call("inspect_archive", {"path": "source.tar"}))
            with self.assertRaises(ToolFailureError):
                tools.call("inspect_archive", {"path": "../source.tar"})

    def test_tool_translates_archive_errors_and_validates_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.zip").write_bytes(b"not an archive")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            with self.assertRaisesRegex(ToolFailureError, "not a supported"):
                tools.call("inspect_archive", {"path": "bad.zip"})
            with self.assertRaisesRegex(ToolFailureError, "member.*string"):
                tools.call("inspect_archive", {"path": "bad.zip", "member": 2})


if __name__ == "__main__":
    unittest.main()
