import base64
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from evolving_agent.mcp_client import connect
from evolving_agent.pdf_images import PdfImageError, inspect_pdf_image


def jpeg(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    output = BytesIO()
    Image.new("RGB", (width, height), color).save(output, format="JPEG")
    return output.getvalue()


def pdf_with_images(images: list[bytes], *, ascii85: bool = False) -> bytes:
    objects = []
    for number, image in enumerate(images, 1):
        if ascii85:
            payload = base64.a85encode(image, adobe=True)
            filters = "/Filter [/ASCII85Decode /DCTDecode]"
        else:
            payload = image
            filters = "/Filter /DCTDecode"
        objects.append(
            f"{number} 0 obj\n<< /Type /XObject /Subtype /Image {filters} "
            f"/Length {len(payload)} >>\nstream\n".encode()
            + payload
            + b"\nendstream\nendobj\n"
        )
    return b"%PDF-1.4\n" + b"".join(objects) + b"%%EOF\n"


class PdfImageExtractionTests(unittest.TestCase):
    def test_extracts_raw_and_ascii85_wrapped_jpegs_by_one_based_index(self):
        first = jpeg(7, 5, (255, 0, 0))
        second = jpeg(11, 9, (0, 0, 255))

        raw = inspect_pdf_image(pdf_with_images([first, second]), 2)
        wrapped = inspect_pdf_image(pdf_with_images([first], ascii85=True), 1)

        self.assertEqual((raw.info.width, raw.info.height), (11, 9))
        self.assertEqual((raw.index, raw.total, raw.object_number), (2, 2, 2))
        self.assertEqual(wrapped.data, first)
        self.assertEqual(wrapped.info.mime_type, "image/jpeg")

    def test_reports_absent_and_out_of_range_images(self):
        with self.assertRaisesRegex(PdfImageError, "no usable embedded JPEG"):
            inspect_pdf_image(b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj", 1)
        with self.assertRaisesRegex(PdfImageError, "has 1 usable"):
            inspect_pdf_image(pdf_with_images([jpeg(2, 2, (1, 2, 3))]), 2)

    def test_tool_publishes_and_returns_multimodal_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = jpeg(13, 6, (10, 20, 30))
            (root / "scan.pdf").write_bytes(pdf_with_images([source]))
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_pdf_image", published)
            outcome = client.call("inspect_pdf_image", {"path": "scan.pdf"})

            self.assertFalse(outcome.is_error)
            self.assertIn("1 of 1", outcome.text)
            self.assertIn("not a rendered page", outcome.text)
            self.assertEqual(outcome.images[0].data, source)
            self.assertEqual(outcome.images[0].mime_type, "image/jpeg")

    def test_invalid_index_is_a_tool_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scan.pdf").write_bytes(pdf_with_images([jpeg(2, 2, (1, 1, 1))]))
            outcome = connect(root).call(
                "inspect_pdf_image", {"path": "scan.pdf", "index": 0}
            )
            self.assertTrue(outcome.is_error)
            self.assertIn("positive integer", outcome.text)


if __name__ == "__main__":
    unittest.main()
