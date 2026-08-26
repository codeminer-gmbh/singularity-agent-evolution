from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from evolving_agent.commands import CommandRunner
from evolving_agent.document_images import DocumentImageError, extract_document_images
from evolving_agent.mcp_client import connect
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


def raster(fmt: str = "PNG", size: tuple[int, int] = (7, 5)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, (20, 80, 140)).save(output, format=fmt)
    return output.getvalue()


def package(parts: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in parts.items():
            archive.writestr(name, payload)
    return output.getvalue()


class DocumentImageExtractionTests(unittest.TestCase):
    def test_package_discovers_images_by_content_in_archive_order(self) -> None:
        png = raster()
        jpeg = raster("JPEG", (3, 4))
        data = package({
            "word/document.xml": b"<document/>",
            "word/media/chart.bin": png,
            "word/media/photo.jpg": jpeg,
        })
        found = extract_document_images(data, "report.docx")
        self.assertEqual([item.name for item in found], [
            "word/media/chart.bin", "word/media/photo.jpg"
        ])
        self.assertEqual(found[0].info.mime_type, "image/png")
        self.assertEqual((found[1].info.width, found[1].info.height), (3, 4))

    def test_pdf_extracts_direct_length_dct_stream(self) -> None:
        jpeg = raster("JPEG", (6, 2))
        pdf = (
            b"%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Image "
            b"/Filter /DCTDecode /Length " + str(len(jpeg)).encode() +
            b" >>\nstream\n" + jpeg + b"\nendstream\nendobj\n%%EOF"
        )
        found = extract_document_images(pdf, "scan.pdf")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].data, jpeg)
        self.assertEqual((found[0].info.width, found[0].info.height), (6, 2))

    def test_rejects_unsupported_type_and_malformed_package(self) -> None:
        with self.assertRaisesRegex(DocumentImageError, "Unsupported document"):
            extract_document_images(b"x", "notes.txt")
        with self.assertRaisesRegex(DocumentImageError, "valid document ZIP"):
            extract_document_images(b"x", "notes.pptx")


class DocumentImageToolTests(unittest.TestCase):
    def test_lists_then_returns_embedded_image_over_mcp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            png = raster(size=(9, 4))
            (root / "slides.pptx").write_bytes(package({
                "ppt/slides/slide1.xml": b"<slide/>",
                "ppt/media/image1.png": png,
            }))
            client = connect(root)
            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_document_image", published)

            listing = client.call("inspect_document_image", {"path": "slides.pptx"})
            image = client.call("inspect_document_image", {
                "path": "slides.pptx", "image_number": 1,
            })
            self.assertFalse(listing.is_error)
            self.assertIn("9x4", listing.text)
            self.assertFalse(image.is_error)
            self.assertEqual(image.images[0].data, png)
            self.assertIn("ppt/media/image1.png", image.text)

    def test_out_of_range_selection_is_actionable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "empty.docx").write_bytes(package({"word/document.xml": b"<x/>"}))
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            with self.assertRaisesRegex(ToolFailureError, "No inspectable"):
                tools.call("inspect_document_image", {
                    "path": "empty.docx", "image_number": 1,
                })


if __name__ == "__main__":
    unittest.main()
