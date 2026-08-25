from __future__ import annotations

import io
import unittest

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from evolving_agent.documents import DocumentError, extract_document, page_text


def make_text_pdf(*texts: str) -> bytes:
    """Build a tiny standards-compliant PDF without another test dependency."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    for text in texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_ref}
                )
            }
        )
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        page.replace_contents(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class PdfDocumentTests(unittest.TestCase):
    def test_extracts_text_with_page_boundaries(self) -> None:
        result = extract_document(make_text_pdf("First page", "Second page"), "paper.PDF")
        self.assertIn("[Page 1 of 2]\nFirst page", result)
        self.assertIn("[Page 2 of 2]\nSecond page", result)

    def test_marks_image_only_or_blank_pages(self) -> None:
        result = extract_document(make_text_pdf(""), "blank.pdf")
        self.assertIn("[Page 1 of 1]", result)
        self.assertIn("no extractable text", result)

    def test_rejects_password_protected_pdf(self) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.encrypt("secret")
        output = io.BytesIO()
        writer.write(output)
        with self.assertRaisesRegex(DocumentError, "Password-protected"):
            extract_document(output.getvalue(), "secret.pdf")

    def test_rejects_malformed_pdf_as_domain_error(self) -> None:
        with self.assertRaisesRegex(DocumentError, "Could not read PDF"):
            extract_document(b"%PDF-1.7 definitely not a PDF", "broken.pdf")

    def test_pdf_output_uses_existing_character_paging(self) -> None:
        extracted = extract_document(make_text_pdf("Paging works"), "paper.pdf")
        result = page_text(extracted, start_character=2, max_characters=100)
        self.assertTrue(result.startswith("Characters 2-"))
        self.assertIn("Page 1", result)


if __name__ == "__main__":
    unittest.main()
