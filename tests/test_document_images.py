import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

from evolving_agent.document_images import DocumentImageError, extract_document_image
from evolving_agent.mcp_client import connect


def _png(color="navy", size=(8, 6)):
    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


def _package(entries):
    output = BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return output.getvalue()


class DocumentImageExtractionTests(unittest.TestCase):
    def test_docx_images_are_validated_and_indexed_in_member_order(self):
        first = _png("red", (5, 4))
        second = _png("green", (9, 7))
        package = _package([
            ("[Content_Types].xml", b"<Types/>"),
            ("word/document.xml", b"<document/>"),
            ("word/media/broken.png", b"not an image"),
            ("word/media/first.png", first),
            ("word/media/second.png", second),
            ("docProps/thumbnail.png", _png()),
        ])

        image = extract_document_image(package, "report.docx", 2)

        self.assertEqual(image.data, second)
        self.assertEqual(image.member, "word/media/second.png")
        self.assertEqual((image.index, image.total), (2, 2))
        self.assertEqual((image.info.width, image.info.height), (9, 7))

    def test_recognizes_each_supported_package_family(self):
        fixtures = [
            ("slides.pptx", "ppt/presentation.xml", "ppt/media/picture.png"),
            ("book.xlsx", "xl/workbook.xml", "xl/media/picture.png"),
            ("book.epub", "META-INF/container.xml", "OEBPS/assets/picture.png"),
            ("notes.odt", "META-INF/manifest.xml", "Pictures/picture.png"),
        ]
        for path, sentinel, media in fixtures:
            with self.subTest(path=path):
                entries = [(sentinel, b"x"), (media, _png())]
                if path.endswith((".pptx", ".xlsx")):
                    entries.insert(0, ("[Content_Types].xml", b"x"))
                image = extract_document_image(_package(entries), path)
                self.assertEqual(image.member, media)

    def test_rejects_zip_spoof_and_reports_invalid_or_missing_index(self):
        spoof = _package([("word/media/image.png", _png())])
        with self.assertRaisesRegex(DocumentImageError, "not a recognized"):
            extract_document_image(spoof, "fake.docx")

        package = _package([
            ("[Content_Types].xml", b"x"),
            ("word/document.xml", b"x"),
            ("word/media/bad.png", b"broken"),
        ])
        with self.assertRaisesRegex(DocumentImageError, "0 inspectable.*skipped 1"):
            extract_document_image(package, "bad.docx", 1)


class DocumentImageToolTests(unittest.TestCase):
    def test_published_tool_returns_image_with_navigation_and_preserves_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = _package([
                ("[Content_Types].xml", b"x"),
                ("ppt/presentation.xml", b"x"),
                ("ppt/media/chart.png", _png("purple", (12, 10))),
                ("ppt/media/photo.jpg", self._jpeg()),
            ])
            path = root / "deck.pptx"
            path.write_bytes(package)
            client = connect(root)

            tools = {item.name: item for item in client.list_tools()}
            self.assertIn("inspect_document_image", tools)
            self.assertEqual(
                tools["inspect_document_image"].input_schema["required"], ["path"]
            )
            result = client.call("inspect_document_image", {
                "path": "deck.pptx", "image_index": 1,
            })

            self.assertFalse(result.is_error, result.text)
            self.assertIn("Document image 1/2", result.text)
            self.assertIn("ppt/media/chart.png", result.text)
            self.assertIn("image_index=2", result.text)
            self.assertEqual(len(result.images), 1)
            self.assertEqual(result.images[0].mime_type, "image/png")
            self.assertEqual(path.read_bytes(), package)

    @staticmethod
    def _jpeg():
        output = BytesIO()
        Image.new("RGB", (3, 3), "orange").save(output, format="JPEG")
        return output.getvalue()

    def test_out_of_range_is_recoverable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "empty.odp").write_bytes(_package([
                ("META-INF/manifest.xml", b"x"),
            ]))
            result = connect(root).call("inspect_document_image", {
                "path": "empty.odp", "image_index": 1,
            })
            self.assertTrue(result.is_error)
            self.assertIn("0 inspectable", result.text)


if __name__ == "__main__":
    unittest.main()
