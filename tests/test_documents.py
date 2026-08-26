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

    def test_rejects_malformed_pdf_and_invalid_packages(self) -> None:
        with self.assertRaisesRegex(DocumentError, "not a PDF"):
            extract_document(b"text", "notes.pdf")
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
            with self.assertRaisesRegex(ToolFailureError, "not a PDF"):
                tools.call("read_document", {"path": "bad.pdf"})


class SearchDocumentsToolTests(unittest.TestCase):
    def test_searches_across_extracted_documents_with_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "first.docx").write_bytes(package({
                "word/document.xml": "<document><p><t>Alpha NEEDLE omega</t></p></document>"
            }))
            (root / "page.html").write_text("<html><body>another needle here</body></html>")
            (root / "ignored.txt").write_text("needle")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))

            definition = next(item for item in tools.definitions()
                              if item.name == "search_documents")
            self.assertEqual(["query"], definition.input_schema["required"])
            output = tools.call("search_documents", {
                "query": "needle", "case_sensitive": False,
            })

            self.assertIn("first.docx:character 7:", output)
            self.assertIn("page.html:character 9:", output)
            self.assertNotIn("ignored.txt", output)
            self.assertIn("[searched 2 documents", output)

    def test_bounds_results_and_skips_bad_documents_in_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "good.html").write_text("hit hit hit")
            (root / "bad.pdf").write_bytes(b"bad")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            output = tools.call("search_documents", {
                "query": "hit", "max_results": 2,
            })
            self.assertEqual(2, output.count("good.html:character"))
            self.assertIn("skipped 1 unreadable document", output)
            self.assertIn("results truncated", output)

    def test_direct_bad_or_unsupported_document_has_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.pdf").write_bytes(b"bad")
            (root / "plain.txt").write_text("needle")
            tools = WorkspaceTools(Workspace(root), CommandRunner(root))
            with self.assertRaisesRegex(ToolFailureError, "not a PDF"):
                tools.call("search_documents", {"query": "x", "path": "bad.pdf"})
            with self.assertRaisesRegex(ToolFailureError, "Unsupported document type"):
                tools.call("search_documents", {"query": "x", "path": "plain.txt"})


if __name__ == "__main__":
    unittest.main()
