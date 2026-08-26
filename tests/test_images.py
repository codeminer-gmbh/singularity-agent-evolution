import io
import tempfile
import unittest
import zipfile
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

    def test_document_images_are_naturally_ordered_and_returned_as_visual_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def png(color):
                output = io.BytesIO()
                Image.new("RGB", (4, 3), color).save(output, format="PNG")
                return output.getvalue()

            first = png((255, 0, 0))
            tenth = png((0, 0, 255))
            with zipfile.ZipFile(root / "slides.pptx", "w") as package:
                # Deliberately reverse lexical/natural order and include a vector
                # format that model image inputs cannot consume.
                package.writestr("ppt/media/image10.png", tenth)
                package.writestr("ppt/media/image2.png", first)
                package.writestr("ppt/media/diagram.svg", "<svg/>")

            client = connect(root)
            published = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_document_image", published)

            one = client.call("inspect_document_image", {"path": "slides.pptx"})
            two = client.call(
                "inspect_document_image",
                {"path": "slides.pptx", "image_number": 2},
            )

            self.assertFalse(one.is_error)
            self.assertIn("image 1 of 2", one.text)
            self.assertIn("image2.png", one.text)
            self.assertEqual(one.images[0].data, first)
            self.assertIn("image10.png", two.text)
            self.assertEqual(two.images[0].data, tenth)

    def test_document_image_errors_report_empty_and_out_of_range_selections(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with zipfile.ZipFile(root / "empty.docx", "w") as package:
                package.writestr("word/document.xml", "<document/>")
            client = connect(root)

            empty = client.call("inspect_document_image", {"path": "empty.docx"})
            invalid = client.call(
                "inspect_document_image",
                {"path": "empty.docx", "image_number": 0},
            )

            self.assertTrue(empty.is_error)
            self.assertIn("contains no supported", empty.text)
            self.assertTrue(invalid.is_error)
            self.assertIn("positive integer", invalid.text)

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
