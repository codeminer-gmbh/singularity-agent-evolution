import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_crop_and_animation_frame_return_requested_visual_view(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = Image.new("RGB", (100, 60), "red")
            for x in range(50, 100):
                for y in range(60):
                    image.putpixel((x, y), (0, 0, 255))
            image.save(root / "split.png")

            first = Image.new("RGB", (20, 10), "red")
            second = Image.new("RGB", (20, 10), "blue")
            first.save(
                root / "animated.gif", save_all=True, append_images=[second],
                duration=100, loop=0,
            )
            client = connect(root)

            cropped = client.call(
                "inspect_image",
                {"path": "split.png", "crop": {"x": 50, "y": 0, "width": 50, "height": 60}},
            )
            framed = client.call("inspect_image", {"path": "animated.gif", "frame": 1})

            self.assertFalse(cropped.is_error, cropped.text)
            self.assertIn("crop (50, 0, 50, 60)", cropped.text)
            with Image.open(io.BytesIO(cropped.images[0].data)) as view:
                self.assertEqual(view.size, (50, 60))
                self.assertEqual(view.convert("RGB").getpixel((25, 25)), (0, 0, 255))
            self.assertFalse(framed.is_error, framed.text)
            self.assertIn("frame 2/2", framed.text)
            with Image.open(io.BytesIO(framed.images[0].data)) as view:
                self.assertEqual(view.convert("RGB").getpixel((5, 5)), (0, 0, 255))

    def test_processed_view_downscales_and_reports_bad_regions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (800, 400), "green").save(root / "large.png")
            client = connect(root)

            resized = client.call(
                "inspect_image", {"path": "large.png", "max_dimension": 256}
            )
            bad_crop = client.call(
                "inspect_image",
                {"path": "large.png", "crop": {"x": 799, "y": 0, "width": 2, "height": 1}},
            )
            bad_frame = client.call("inspect_image", {"path": "large.png", "frame": 1})

            self.assertFalse(resized.is_error, resized.text)
            self.assertIn("256x128", resized.text)
            self.assertTrue(bad_crop.is_error)
            self.assertIn("exceeds", bad_crop.text)
            self.assertTrue(bad_frame.is_error)
            self.assertIn("valid frames", bad_frame.text)

    def test_high_entropy_views_obey_the_encoded_payload_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            noisy = Image.frombytes("RGB", (512, 512), os.urandom(512 * 512 * 3))
            noisy.save(root / "noise.png")
            client = connect(root)

            # A deliberately small limit makes both PNG fallback and repeated
            # JPEG downscaling observable without allocating a huge fixture.
            with patch("evolving_agent.images._MAX_RENDERED_BYTES", 10_000):
                outcome = client.call(
                    "inspect_image", {"path": "noise.png", "max_dimension": 512}
                )

            self.assertFalse(outcome.is_error, outcome.text)
            self.assertEqual(outcome.images[0].mime_type, "image/jpeg")
            self.assertLessEqual(len(outcome.images[0].data), 10_000)
            with Image.open(io.BytesIO(outcome.images[0].data)) as view:
                self.assertLess(view.width, 512)
                self.assertLess(view.height, 512)
                self.assertIn(f": {view.width}x{view.height},", outcome.text)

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
