import tempfile
import unittest
import zlib
from io import BytesIO
from pathlib import Path

from PIL import Image

from evolving_agent.mcp_client import connect
from evolving_agent.pdf_images import PdfImageError, _undo_predictor, extract_pdf_page_image


def _pdf_with_image(image_stream: bytes, dictionary: bytes, content: bytes = b"q /Scan Do Q") -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] "
        b"/Resources << /XObject << /Scan 4 0 R >> >> /Contents 5 0 R >>",
        dictionary + b"\nstream\n" + image_stream + b"\nendstream",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    for number, body in enumerate(objects, 1):
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    return bytes(output) + b"%%EOF\n"


class PdfPageImageTests(unittest.TestCase):
    def test_mcp_tool_extracts_scanned_jpeg_page_and_supports_crop(self):
        source = Image.new("RGB", (80, 40), (10, 25, 200))
        encoded = BytesIO()
        source.save(encoded, "JPEG", quality=95)
        pdf = _pdf_with_image(
            encoded.getvalue(),
            b"<< /Type /XObject /Subtype /Image /Width 80 /Height 40 "
            b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode >>",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scan.pdf").write_bytes(pdf)
            client = connect(root)
            published = {tool.name for tool in client.list_tools()}
            self.assertIn("inspect_pdf_page", published)

            outcome = client.call(
                "inspect_pdf_page",
                {"path": "scan.pdf", "page_number": 1, "x": 20, "y": 5, "width": 40, "height": 20},
            )

            self.assertFalse(outcome.is_error, outcome.text)
            self.assertIn("80x40 JPEG", outcome.text)
            self.assertEqual(len(outcome.images), 1)
            with Image.open(BytesIO(outcome.images[0].data)) as viewed:
                self.assertEqual(viewed.size, (40, 20))

    def test_flate_rgb_with_png_predictor_is_decoded(self):
        # Two RGB rows, each prefixed with the PNG "None" predictor byte.
        raw = b"\x00" + bytes([255, 0, 0, 0, 255, 0]) + b"\x00" + bytes([0, 0, 255, 255, 255, 255])
        pdf = _pdf_with_image(
            zlib.compress(raw),
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 "
            b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
            b"/DecodeParms << /Predictor 15 /Columns 2 /Colors 3 /BitsPerComponent 8 >> >>",
        )

        page = extract_pdf_page_image(pdf, 1)

        self.assertEqual((page.width, page.height), (2, 2))
        with Image.open(BytesIO(page.data)) as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(image.getpixel((0, 1)), (0, 0, 255))

    def test_group4_ccitt_scanned_page_is_decoded(self):
        source = Image.new("1", (32, 16), 1)
        for x in range(16):
            source.putpixel((x, x), 0)
        encoded = BytesIO()
        source.save(encoded, "TIFF", compression="group4")
        encoded.seek(0)
        with Image.open(encoded) as tiff:
            offset = tiff.tag_v2[273][0]
            count = tiff.tag_v2[279][0]
        strip = encoded.getvalue()[offset:offset + count]
        pdf = _pdf_with_image(
            strip,
            b"<< /Type /XObject /Subtype /Image /Width 32 /Height 16 "
            b"/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode "
            b"/DecodeParms << /K -1 /Columns 32 /Rows 16 >> >>",
        )

        page = extract_pdf_page_image(pdf, 1)

        self.assertEqual(page.source_filter, "CCITT Group 4")
        with Image.open(BytesIO(page.data)) as decoded:
            self.assertEqual(decoded.size, (32, 16))
            self.assertLess(decoded.getpixel((0, 0)), decoded.getpixel((20, 0)))

    def test_page_range_and_vector_page_fail_actionably(self):
        pdf = _pdf_with_image(
            b"not-jpeg",
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 "
            b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode >>",
            content=b"0 0 m 10 10 l S",
        )
        with self.assertRaisesRegex(PdfImageError, "outside this 1-page"):
            extract_pdf_page_image(pdf, 2)
        with self.assertRaisesRegex(PdfImageError, "no supported embedded raster"):
            extract_pdf_page_image(pdf, 1)

    def test_paeth_predictor(self):
        # Filter 4: second pixel predicts from left; encoded delta reconstructs 20.
        self.assertEqual(_undo_predictor(bytes([4, 10, 10]), 15, 2, 1, 1), bytes([10, 20]))


if __name__ == "__main__":
    unittest.main()
