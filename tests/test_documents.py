from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from evolving_agent.commands import CommandRunner
from evolving_agent.documents import DocumentError, extract_document, page_text
from evolving_agent.tools import ToolFailureError, WorkspaceTools
from evolving_agent.workspace import Workspace


def package(parts: dict[str, str | bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in parts.items():
            archive.writestr(name, value.encode() if isinstance(value, str) else value)
    return output.getvalue()


def text_pdf(pages: list[str]) -> bytes:
    """Create a small PDF without depending on a document-generation package."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_reference = writer._add_object(font)
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_reference})
        })
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class DocumentExtractionTests(unittest.TestCase):
    def test_docx_preserves_paragraphs_and_headers(self) -> None:
        data = package({
            "word/document.xml": (
                '<w:document xmlns:w="urn:w"><w:body><w:p><w:r><w:t>Hello</w:t>'
                '</w:r></w:p><w:p><w:r><w:t>world</w:t></w:r></w:p></w:body></w:document>'
            ),
            "word/header1.xml": (
                '<w:hdr xmlns:w="urn:w"><w:p><w:r><w:t>Company</w:t></w:r></w:p></w:hdr>'
            ),
        })
        text = extract_document(data, "report.docx")
        self.assertIn("Hello\nworld", text)
        self.assertIn("[header1]\nCompany", text)

    def test_xlsx_resolves_shared_inline_and_formula_cells(self) -> None:
        data = package({
            "xl/workbook.xml": (
                '<workbook xmlns="urn:x"><sheets><sheet name="Budget"/></sheets></workbook>'
            ),
            "xl/sharedStrings.xml": '<sst xmlns="urn:x"><si><t>Revenue</t></si></sst>',
            "xl/worksheets/sheet1.xml": (
                '<worksheet xmlns="urn:x"><sheetData><row>'
                '<c r="A1" t="s"><v>0</v></c>'
                '<c r="B1" t="inlineStr"><is><t>USD</t></is></c>'
                '<c r="C1"><f>SUM(C2:C9)</f><v>42</v></c>'
                '</row></sheetData></worksheet>'
            ),
        })
        text = extract_document(data, "book.xlsx")
        self.assertIn("[Sheet: Budget]", text)
        self.assertIn("A1: Revenue", text)
        self.assertIn("B1: USD", text)
        self.assertIn("C1: =SUM(C2:C9) -> 42", text)

    def test_epub_uses_spine_not_lexical_archive_order(self) -> None:
        data = package({
            "META-INF/container.xml": (
                '<container xmlns="urn:o"><rootfiles><rootfile full-path="OPS/book.opf"/>'
                '</rootfiles></container>'
            ),
            "OPS/book.opf": (
                '<package xmlns="urn:o"><manifest>'
                '<item id="ending" href="z.xhtml"/><item id="opening" href="a.xhtml"/>'
                '</manifest><spine><itemref idref="ending"/><itemref idref="opening"/>'
                '</spine></package>'
            ),
            "OPS/a.xhtml": "<html><body>Opening second</body></html>",
            "OPS/z.xhtml": "<html><body>Ending first</body></html>",
        })
        text = extract_document(data, "story.epub")
        self.assertLess(text.index("Ending first"), text.index("Opening second"))

    def test_html_ignores_program_content(self) -> None:
        text = extract_document(
            b"<h1>Title</h1><script>secret()</script><p>Hello &amp; goodbye</p>",
            "index.html",
        )
        self.assertIn("Title", text)
        self.assertIn("Hello & goodbye", text)
        self.assertNotIn("secret", text)

    def test_pdf_extracts_text_with_page_boundaries(self) -> None:
        text = extract_document(text_pdf(["First page", "Second page"]), "brief.pdf")
        self.assertIn("[Page 1]\nFirst page", text)
        self.assertIn("[Page 2]\nSecond page", text)
        self.assertLess(text.index("First page"), text.index("Second page"))

    def test_pdf_reports_blank_pages(self) -> None:
        self.assertEqual(
            "[Page 1]\n[no extractable text]",
            extract_document(text_pdf([""]), "scan.pdf"),
        )

    def test_rejects_unsupported_and_invalid_documents(self) -> None:
        with self.assertRaisesRegex(DocumentError, "Unsupported"):
            extract_document(b"text", "notes.txt")
        with self.assertRaisesRegex(DocumentError, "Could not read PDF"):
            extract_document(b"not a pdf", "notes.pdf")
        with self.assertRaisesRegex(DocumentError, "valid document ZIP"):
            extract_document(b"not a zip", "notes.docx")

    def test_page_metadata_supports_followup_reads(self) -> None:
        self.assertEqual("[characters 3-5 of 6] [more: call again with start_character=6]\ncde",
                         page_text("abcdef", start_character=3, max_characters=3))
        with self.assertRaisesRegex(DocumentError, "beyond"):
            page_text("short", start_character=7, max_characters=3)


class ReadDocumentToolTests(unittest.TestCase):
    def test_tool_is_published_and_pages_real_workspace_document(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            content = "abcdefghij" * 11
            (root / "sample.docx").write_bytes(package({
                "word/document.xml": f'<document><p><t>{content}</t></p></document>'
            }))
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            definition = next(item for item in tools.definitions() if item.name == "read_document")
            self.assertEqual(["path"], definition.input_schema["required"])
            output = tools.call("read_document", {
                "path": "sample.docx", "start_character": 2, "max_characters": 100,
            })
            self.assertIn("[characters 2-101 of 110]", output)
            self.assertTrue(output.endswith(content[1:101]))

    def test_tool_translates_document_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.pdf").write_bytes(b"x")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            with self.assertRaisesRegex(ToolFailureError, "Could not read PDF"):
                tools.call("read_document", {"path": "bad.pdf"})

    def test_document_extraction_is_cached_but_invalidated_after_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "sample.html"
            path.write_text("first")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            first = tools.call("read_document", {"path": "sample.html"})
            cache = tools._document_cache
            self.assertIn("first", first)
            tools.call("read_document", {"path": "sample.html"})
            self.assertIs(cache, tools._document_cache)

            path.write_text("second")
            second = tools.call("read_document", {"path": "sample.html"})
            self.assertIn("second", second)
            self.assertIsNot(cache, tools._document_cache)


if __name__ == "__main__":
    unittest.main()
