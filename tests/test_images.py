import tempfile
import unittest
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
