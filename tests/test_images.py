import base64
import tempfile
import unittest
import zlib
from io import BytesIO
from pathlib import Path

from PIL import Image

from evolving_agent.mcp_client import McpClient, McpError, connect


class ImageInspectionIntegrationTests(unittest.TestCase):
    def test_published_tool_returns_validated_image_and_caption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "chart.png"
            Image.new("RGB", (3, 2), (12, 34, 56)).save(image_path)
            original = image_path.read_bytes()
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_image", published)
            self.assertEqual(
                published["inspect_image"].input_schema["required"], ["path"]
            )

            outcome = client.call("inspect_image", {"path": "chart.png"})

            self.assertFalse(outcome.is_error)
            self.assertIn("3x2", outcome.text)
            self.assertEqual(len(outcome.images), 1)
            self.assertEqual(outcome.images[0].mime_type, "image/png")
            self.assertEqual(outcome.images[0].data, original)

    def test_pixel_crop_returns_zoomed_png_without_changing_workspace_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "quadrants.jpg"
            source = Image.new("RGB", (100, 80), "black")
            for x in range(50, 100):
                for y in range(20, 60):
                    source.putpixel((x, y), (230, 20, 40))
            source.save(image_path, quality=100, subsampling=0)
            original = image_path.read_bytes()
            client = connect(root)

            outcome = client.call(
                "inspect_image",
                {
                    "path": "quadrants.jpg",
                    "x": 50,
                    "y": 20,
                    "width": 50,
                    "height": 40,
                    "max_dimension": 512,
                },
            )

            self.assertFalse(outcome.is_error, outcome.text)
            self.assertIn("crop x=50", outcome.text)
            self.assertEqual(outcome.images[0].mime_type, "image/png")
            with Image.open(BytesIO(outcome.images[0].data)) as viewed:
                self.assertEqual(viewed.size, (50, 40))
                red, green, blue = viewed.getpixel((25, 20))
                self.assertGreater(red, 200)
                self.assertLess(green, 50)
                self.assertLess(blue, 60)
            self.assertEqual(image_path.read_bytes(), original)

    def test_explicit_max_dimension_returns_scaled_overview(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (400, 200), "navy").save(root / "wide.png")
            client = connect(root)

            outcome = client.call(
                "inspect_image", {"path": "wide.png", "max_dimension": 100}
            )

            self.assertFalse(outcome.is_error, outcome.text)
            self.assertIn("overview", outcome.text)
            with Image.open(BytesIO(outcome.images[0].data)) as viewed:
                self.assertEqual(viewed.size, (100, 50))

    def test_crop_arguments_are_all_or_nothing_and_stay_inside_canvas(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (20, 10), "white").save(root / "small.png")
            client = connect(root)

            partial = client.call(
                "inspect_image", {"path": "small.png", "x": 1, "y": 2}
            )
            outside = client.call(
                "inspect_image",
                {"path": "small.png", "x": 15, "y": 0, "width": 10, "height": 5},
            )

            self.assertTrue(partial.is_error)
            self.assertIn("require x, y, width, and height together", partial.text)
            self.assertTrue(outside.is_error)
            self.assertIn("leaves the 20x10 image", outside.text)

    def test_non_image_and_oversized_dimensions_are_actionable_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "notes.png").write_text("not an image")
            # A valid header is enough for Pillow to learn dimensions without
            # allocating the enormous pixel buffer.
            huge = Image.new("1", (1, 1))
            huge.save(root / "huge.png")
            data = bytearray((root / "huge.png").read_bytes())
            data[16:24] = (20_000).to_bytes(4, "big") * 2
            (root / "huge.png").write_bytes(data)
            client = connect(root)

            invalid = client.call("inspect_image", {"path": "notes.png"})
            oversized = client.call("inspect_image", {"path": "huge.png"})

            self.assertTrue(invalid.is_error)
            self.assertIn("valid supported image", invalid.text)
            self.assertTrue(oversized.is_error)
            self.assertIn("dimensions exceed", oversized.text)


def _image_pdf(objects):
    chunks = [b"%PDF-1.4\n"]
    for number, dictionary, stream in objects:
        chunks.append(
            f"{number} 0 obj\n<< {dictionary} /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream\nendobj\n"
        )
    chunks.append(b"%%EOF\n")
    return b"".join(chunks)


class PdfImageInspectionIntegrationTests(unittest.TestCase):
    def test_jpeg_images_are_paged_as_multimodal_content(self):
        first = BytesIO()
        second = BytesIO()
        Image.new("RGB", (7, 5), "red").save(first, format="JPEG")
        Image.new("RGB", (4, 9), "blue").save(second, format="JPEG")
        pdf = _image_pdf(
            [
                (3, "/Type /XObject /Subtype /Image /Width 7 /Height 5 "
                    "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode", first.getvalue()),
                (8, "/Type /XObject /Subtype /Image /Width 4 /Height 9 "
                    "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode", second.getvalue()),
            ]
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scan.pdf").write_bytes(pdf)
            client = connect(root)

            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_pdf_image", published)
            outcome = client.call(
                "inspect_pdf_image", {"path": "scan.pdf", "image_index": 2}
            )

            self.assertFalse(outcome.is_error, outcome.text)
            self.assertIn("PDF image 2/2", outcome.text)
            self.assertIn("object 8", outcome.text)
            self.assertIn("last inspectable image", outcome.text)
            self.assertEqual(outcome.images[0].mime_type, "image/jpeg")
            with Image.open(BytesIO(outcome.images[0].data)) as viewed:
                self.assertEqual(viewed.size, (4, 9))

    def test_pdf_ascii85_wrapper_without_opening_marker_is_decoded(self):
        pixels = bytes((11, 22, 33))
        # PDF ASCII85 streams conventionally end in ~> but need not start <~.
        stream = base64.a85encode(zlib.compress(pixels), adobe=True)[2:]
        pdf = _image_pdf(
            [(1, "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB "
                  "/BitsPerComponent 8 /Filter [/ASCII85Decode /FlateDecode]", stream)]
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "wrapped.pdf").write_bytes(pdf)

            outcome = connect(root).call(
                "inspect_pdf_image", {"path": "wrapped.pdf"}
            )

            self.assertFalse(outcome.is_error, outcome.text)
            with Image.open(BytesIO(outcome.images[0].data)) as viewed:
                self.assertEqual(viewed.getpixel((0, 0)), (11, 22, 33))

    def test_flate_pixels_and_png_predictor_are_rendered_to_png(self):
        # One RGB scanline using PNG Sub filtering (filter byte 1).
        actual = bytes((10, 20, 30, 40, 50, 60))
        filtered = bytes((1, 10, 20, 30, 30, 30, 30))
        stream = zlib.compress(filtered)
        pdf = _image_pdf(
            [(1, "/Subtype /Image /Width 2 /Height 1 /ColorSpace /DeviceRGB "
                  "/BitsPerComponent 8 /Filter /FlateDecode "
                  "/DecodeParms << /Predictor 12 /Colors 3 /Columns 2 >>", stream)]
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "pixels.pdf").write_bytes(pdf)
            outcome = connect(root).call("inspect_pdf_image", {"path": "pixels.pdf"})

            self.assertFalse(outcome.is_error, outcome.text)
            self.assertEqual(outcome.images[0].mime_type, "image/png")
            with Image.open(BytesIO(outcome.images[0].data)) as viewed:
                self.assertEqual(viewed.tobytes(), actual)

    def test_missing_and_unsupported_images_give_actionable_error(self):
        stream = zlib.compress(b"pixels")
        pdf = _image_pdf(
            [(2, "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 1 "
                  "/ColorSpace /DeviceGray /Filter /FlateDecode", stream)]
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "unsupported.pdf").write_bytes(pdf)
            result = connect(root).call(
                "inspect_pdf_image", {"path": "unsupported.pdf"}
            )

            self.assertTrue(result.is_error)
            self.assertIn("0 inspectable embedded image", result.text)
            self.assertIn("unsupported 1-bit", result.text)


class FakeImageServer:
    def __init__(self, content, *, is_error=False):
        self.content = content
        self.is_error = is_error

    def handle(self, request):
        return {
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": {"content": self.content, "isError": self.is_error},
        }


class McpImageValidationTests(unittest.TestCase):
    def test_malformed_or_failed_image_content_is_rejected(self):
        malformed = McpClient(
            FakeImageServer(
                [{"type": "image", "data": "not base64!", "mimeType": "image/png"}]
            )
        )
        failed = McpClient(
            FakeImageServer(
                [{"type": "image", "data": "AA==", "mimeType": "image/png"}],
                is_error=True,
            )
        )

        with self.assertRaisesRegex(McpError, "valid base64"):
            malformed.call("anything", {})
        with self.assertRaisesRegex(McpError, "failed tool result"):
            failed.call("anything", {})


if __name__ == "__main__":
    unittest.main()
