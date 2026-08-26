import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from evolving_agent.mcp_client import connect
from evolving_agent.package_images import PackageImageError, extract_package_image


def _png(size=(7, 5), color="teal"):
    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


def _package(members):
    output = BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
    return output.getvalue()


class PackageImageUnitTests(unittest.TestCase):
    def test_ppt_media_uses_natural_order_and_reports_slide_reference(self):
        relationship = b'''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
          <Relationship Id="rId2" Type="image" Target="../media/image2.png"/>
        </Relationships>'''
        package = _package([
            ("ppt/media/image10.png", _png((10, 1), "red")),
            ("ppt/media/image2.png", _png((2, 1), "blue")),
            ("ppt/slides/_rels/slide3.xml.rels", relationship),
        ])

        first = extract_package_image(package, "deck.pptx", 1)
        second = extract_package_image(package, "deck.pptx", 2)

        self.assertEqual(first.member, "ppt/media/image2.png")
        self.assertEqual(first.referenced_by, ("ppt/slides/slide3.xml",))
        self.assertEqual((first.width, first.total), (2, 2))
        self.assertEqual(second.member, "ppt/media/image10.png")

    def test_open_document_and_epub_media_areas_are_supported(self):
        odt = _package([
            ("mimetype", b"application/vnd.oasis.opendocument.text"),
            ("Pictures/photo.jpg", _jpeg()),
            ("Thumbnails/thumbnail.png", _png()),
        ])
        epub = _package([
            ("META-INF/cover.png", _png()),
            ("OEBPS/images/cover.png", _png((9, 4))),
        ])

        self.assertEqual(extract_package_image(odt, "notes.odt").member, "Pictures/photo.jpg")
        self.assertEqual(extract_package_image(epub, "book.epub").width, 9)

    def test_unsupported_media_is_counted_and_bad_index_is_actionable(self):
        package = _package([
            ("word/media/vector.emf", b"not supported"),
            ("word/media/image1.png", _png()),
        ])
        image = extract_package_image(package, "report.docx")
        self.assertEqual(image.ignored_media, 1)
        with self.assertRaisesRegex(PackageImageError, "has 1 raster image"):
            extract_package_image(package, "report.docx", 2)

    def test_duplicate_package_names_are_rejected(self):
        duplicate = _package([
            ("word/media/image1.png", _png()),
            ("word/media/image1.png", _png()),
        ])
        with self.assertRaisesRegex(PackageImageError, "duplicate"):
            extract_package_image(duplicate, "bad.docx")

    def test_relationship_scan_has_an_aggregate_file_budget(self):
        relationship = b'<Relationship Target="../media/image1.png"/>'
        package = _package([
            ("ppt/media/image1.png", _png()),
            ("ppt/slides/_rels/slide1.xml.rels", relationship),
        ])
        with patch("evolving_agent.package_images._MAX_RELATIONSHIP_FILES", 0):
            image = extract_package_image(package, "deck.pptx")

        self.assertEqual(image.referenced_by, ())
        self.assertTrue(image.reference_scan_limited)


def _jpeg():
    output = BytesIO()
    Image.new("RGB", (3, 6), "gold").save(output, format="JPEG")
    return output.getvalue()


class PackageImageIntegrationTests(unittest.TestCase):
    def test_tool_is_published_and_returns_multimodal_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "slides.pptx").write_bytes(
                _package([("ppt/media/image1.png", _png((12, 8)))])
            )
            client = connect(root)

            tools = {tool.name: tool for tool in client.list_tools()}
            self.assertIn("inspect_document_image", tools)
            self.assertEqual(
                tools["inspect_document_image"].input_schema["required"], ["path"]
            )
            result = client.call("inspect_document_image", {"path": "slides.pptx"})

            self.assertFalse(result.is_error, result.text)
            self.assertIn("Document image 1/1", result.text)
            self.assertIn("ppt/media/image1.png", result.text)
            self.assertEqual(len(result.images), 1)
            self.assertEqual(result.images[0].mime_type, "image/png")
            with Image.open(BytesIO(result.images[0].data)) as image:
                self.assertEqual(image.size, (12, 8))

            cropped = client.call(
                "inspect_document_image",
                {
                    "path": "slides.pptx",
                    "x": 2,
                    "y": 1,
                    "width": 5,
                    "height": 4,
                    "max_dimension": 128,
                },
            )
            self.assertFalse(cropped.is_error, cropped.text)
            with Image.open(BytesIO(cropped.images[0].data)) as image:
                self.assertEqual(image.size, (5, 4))

    def test_bounded_relationship_scan_is_disclosed_to_the_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "slides.pptx").write_bytes(_package([
                ("ppt/media/image1.png", _png()),
                ("ppt/slides/_rels/slide1.xml.rels", b'<Relationship Target="../media/image1.png"/>'),
            ]))
            with patch("evolving_agent.package_images._MAX_RELATIONSHIP_FILES", 0):
                result = connect(root).call(
                    "inspect_document_image", {"path": "slides.pptx"}
                )

            self.assertFalse(result.is_error, result.text)
            self.assertIn("may be incomplete", result.text)

    def test_wrong_document_type_returns_tool_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "archive.zip").write_bytes(_package([("image.png", _png())]))
            result = connect(root).call(
                "inspect_document_image", {"path": "archive.zip"}
            )
            self.assertTrue(result.is_error)
            self.assertIn("not a supported packaged document", result.text)


if __name__ == "__main__":
    unittest.main()
