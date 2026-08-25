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


def zip_bytes(parts: list[tuple[str, bytes]]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in parts:
            archive.writestr(name, payload)
    return output.getvalue()


def tar_bytes(parts: list[tuple[str, bytes]], mode: str = "w:gz") -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode=mode) as archive:
        for name, payload in parts:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        link = tarfile.TarInfo("unsafe-link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside"
        archive.addfile(link)
    return output.getvalue()


class ArchiveInspectionTests(unittest.TestCase):
    def test_zip_lists_and_reads_exact_text_member(self) -> None:
        data = zip_bytes([
            ("src/main.py", b"print('hello')\n"),
            ("README.md", b"sample bundle"),
        ])
        listing = inspect_archive(data, "code.zip")
        self.assertIn("src/main.py (15 bytes)", listing)
        self.assertIn("[2 members; 2 regular files]", listing)
        self.assertEqual("print('hello')\n", inspect_archive(data, "code.zip", "src/main.py"))

    def test_compressed_tar_reads_files_but_refuses_links(self) -> None:
        data = tar_bytes([("logs/run.txt", b"one\ntwo\n")])
        listing = inspect_archive(data, "logs.tar.gz")
        self.assertIn("logs/run.txt (8 bytes)", listing)
        self.assertIn("unsafe-link (link)", listing)
        self.assertEqual("one\ntwo\n", inspect_archive(data, "logs.tgz", "logs/run.txt"))
        with self.assertRaisesRegex(ArchiveError, "link, not a regular file"):
            inspect_archive(data, "logs.tar.gz", "unsafe-link")

    def test_binary_duplicate_and_unsupported_inputs_are_actionable(self) -> None:
        with self.assertRaisesRegex(ArchiveError, "binary"):
            inspect_archive(zip_bytes([("image.bin", b"a\x00b")]), "a.zip", "image.bin")
        encoded = "hello snowman ☃".encode("utf-16")
        self.assertEqual(
            "hello snowman ☃",
            inspect_archive(zip_bytes([("utf16.txt", encoded)]), "a.zip", "utf16.txt"),
        )
        duplicate = zip_bytes([("same.txt", b"one"), ("same.txt", b"two")])
        with self.assertRaisesRegex(ArchiveError, "duplicate"):
            inspect_archive(duplicate, "a.zip", "same.txt")
        with self.assertRaisesRegex(ArchiveError, "Unsupported"):
            inspect_archive(b"x", "a.rar")

    def test_declared_oversize_member_is_rejected_before_read(self) -> None:
        # Corrupting sizes generally makes a malformed ZIP rather than a safe
        # fixture, so directly verify the practical member bound instead.
        huge = b"x" * 8_000_001
        with self.assertRaisesRegex(ArchiveError, "too large"):
            inspect_archive(zip_bytes([("huge.txt", huge)]), "huge.zip")

    def test_compressed_tar_stream_is_bounded_before_metadata_parsing(self) -> None:
        data = tar_bytes([("tiny.txt", b"ok")])
        with patch("evolving_agent.archives._MAX_TAR_STREAM_BYTES", 100):
            with self.assertRaisesRegex(ArchiveError, "stream safety limit"):
                inspect_archive(data, "tiny.tar.gz")


class InspectArchiveToolTests(unittest.TestCase):
    def test_tool_is_published_and_pages_member_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bundle.zip").write_bytes(zip_bytes([("long.txt", b"abcdefghij" * 20)]))
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            definition = next(item for item in tools.definitions() if item.name == "inspect_archive")
            self.assertEqual(["path"], definition.input_schema["required"])
            result = tools.call("inspect_archive", {
                "path": "bundle.zip", "member": "long.txt",
                "start_character": 2, "max_characters": 100,
            })
            self.assertIn("[characters 2-101 of 200]", result)
            self.assertTrue(result.endswith(("abcdefghij" * 20)[1:101]))

    def test_errors_are_translated_and_invalid_member_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.zip").write_bytes(b"not zip")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            with self.assertRaisesRegex(ToolFailureError, "valid ZIP"):
                tools.call("inspect_archive", {"path": "bad.zip"})
            with self.assertRaisesRegex(ToolFailureError, "non-empty"):
                tools.call("inspect_archive", {"path": "bad.zip", "member": ""})


if __name__ == "__main__":
    unittest.main()
