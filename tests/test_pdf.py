from __future__ import annotations

import zlib
import unittest

from evolving_agent.documents import (
    DocumentError,
    extract_document,
    extract_pdf_page_layout,
    page_text,
)


def _object(number: int, body: bytes) -> bytes:
    return f"\n{number} 0 obj\n".encode() + body + b"\nendobj\n"


def _stream(payload: bytes, *, compressed: bool = False) -> bytes:
    encoded = zlib.compress(payload) if compressed else payload
    filter_name = b" /Filter /FlateDecode" if compressed else b""
    return b"<< /Length " + str(len(encoded)).encode() + filter_name + b" >>\nstream\n" + encoded + b"\nendstream"


def _pdf(*objects: bytes) -> bytes:
    return b"%PDF-1.4\n" + b"".join(objects) + b"%%EOF"


class PdfExtractionTests(unittest.TestCase):
    def test_coordinate_layout_reorders_runs_and_preserves_table_columns(self) -> None:
        # Content order is intentionally bottom-to-top and alternates cells.
        content = b"""BT /F1 10 Tf
1 0 0 1 50 680 Tm (Alice) Tj
1 0 0 1 200 700 Tm (Score) Tj
1 0 0 1 50 700 Tm (Name) Tj
1 0 0 1 200 680 Tm (95) Tj ET"""
        pdf = _pdf(
            _object(1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            _object(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            _object(3, b"<< /Type /Page /Contents 4 0 R >>"),
            _object(4, _stream(content)),
        )

        layout = extract_pdf_page_layout(pdf, "scores.pdf", 1)
        self.assertIn("PDF page 1/1", layout)
        self.assertIn("Name\tScore\nAlice\t95", layout)

    def test_coordinate_layout_applies_page_transform_and_validates_page(self) -> None:
        content = b"q 1 0 0 -1 0 800 cm BT /F1 10 Tf 1 0 0 1 20 20 Tm (Top) Tj 1 0 0 1 20 100 Tm (Lower) Tj ET Q"
        pdf = _pdf(
            _object(1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            _object(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            _object(3, b"<< /Type /Page /Contents 4 0 R >>"),
            _object(4, _stream(content)),
        )
        layout = extract_pdf_page_layout(pdf, "page.pdf", 1)
        self.assertLess(layout.index("Top"), layout.index("Lower"))
        with self.assertRaisesRegex(DocumentError, "beyond"):
            extract_pdf_page_layout(pdf, "page.pdf", 2)

    def test_literal_escapes_arrays_and_page_tree_order(self) -> None:
        # Physical object order is page 4 then page 3; Kids order is authoritative.
        pdf = b"%PDF-1.4\n"
        pdf += _object(1, b"<< /Type /Catalog /Pages 2 0 R >>")
        pdf += _object(2, b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>")
        pdf += _object(4, b"<< /Type /Page /Contents 6 0 R >>")
        pdf += _object(3, b"<< /Type /Page /Contents 5 0 R >>")
        pdf += _object(5, _stream(b"BT (First \\(page\\)) Tj T* [(next) -180 (word)] TJ ET"))
        pdf += _object(6, _stream(b"BT (Second page) Tj ET"))
        pdf += b"%%EOF"

        text = extract_document(pdf, "ordered.pdf")
        self.assertEqual(text, "First (page)\nnext word\n\nSecond page")

    def test_flate_and_tounicode_bfchar_and_bfrange(self) -> None:
        cmap = b"""begincmap
2 beginbfchar
<01> <0048>
<02> <0069>
endbfchar
1 beginbfrange
<03> <04> <0021>
endbfrange
endcmap"""
        content = b"BT /Funi 10 Tf <01020304> Tj ET"
        pdf = b"%PDF-1.7\n"
        pdf += _object(1, b"<< /Type /Catalog /Pages 2 0 R >>")
        pdf += _object(2, b"<< /Type /Pages /Kids [3 0 R] >>")
        pdf += _object(3, b"<< /Type /Page /Resources << /Font << /Funi 7 0 R >> >> /Contents 4 0 R >>")
        pdf += _object(4, _stream(content, compressed=True))
        pdf += _object(7, b"<< /Type /Font /ToUnicode 8 0 R >>")
        pdf += _object(8, _stream(cmap, compressed=True))
        pdf += b"%%EOF"

        self.assertEqual(extract_document(pdf, "unicode.pdf"), "Hi!\"")

    def test_pdf15_compressed_object_stream(self) -> None:
        packed = [
            (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, b"<< /Type /Page /Contents 5 0 R >>"),
        ]
        offset = 0
        header_parts: list[bytes] = []
        bodies: list[bytes] = []
        for number, body in packed:
            header_parts.append(f"{number} {offset}".encode())
            bodies.append(body)
            offset += len(body) + 1
        header = b" ".join(header_parts) + b" "
        payload = header + b" ".join(bodies)
        compressed = zlib.compress(payload)
        object_stream = (
            f"<< /Type /ObjStm /N 3 /First {len(header)} /Length {len(compressed)} ".encode()
            + b"/Filter /FlateDecode >>\nstream\n" + compressed + b"\nendstream"
        )
        pdf = b"%PDF-1.5\n" + _object(9, object_stream)
        pdf += _object(5, _stream(b"BT (From an object stream) Tj ET")) + b"%%EOF"

        self.assertEqual(extract_document(pdf, "modern.pdf"), "From an object stream")

    def test_utf16_hex_string_and_paging(self) -> None:
        content = b"BT <FEFF0041002003A9> Tj ET"
        pdf = b"%PDF-1.4\n" + _object(1, b"<< /Type /Page /Contents 2 0 R >>") + _object(2, _stream(content))
        extracted = extract_document(pdf, "unicode.pdf")
        self.assertEqual(extracted, "A \u03a9")
        self.assertIn("characters 3-3", page_text(extracted, start_character=3, max_characters=100))

    def test_large_or_malformed_image_stream_does_not_hide_page_text(self) -> None:
        # Image payloads are irrelevant to text extraction and should not be
        # decompressed (a common source of PDF decompression bombs).
        pdf = _pdf(
            _object(1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            _object(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            _object(3, b"<< /Type /Page /Contents 4 0 R /Resources << /XObject << /Im 8 0 R >> >> >>"),
            _object(4, _stream(b"BT (Text survives image) Tj ET")),
            _object(8, b"<< /Subtype /Image /Filter /FlateDecode >>\nstream\nnot-zlib\nendstream"),
        )
        self.assertEqual(extract_document(pdf, "image.pdf"), "Text survives image")

    def test_scanned_and_encrypted_fail_informatively(self) -> None:
        image_only = b"%PDF-1.4\n" + _object(1, b"<< /Type /Page >>")
        with self.assertRaisesRegex(DocumentError, "scanned/image-only"):
            extract_document(image_only, "scan.pdf")
        encrypted = b"%PDF-1.4\n/Encrypt " + _object(1, b"<< /Type /Page >>")
        with self.assertRaisesRegex(DocumentError, "Encrypted"):
            extract_document(encrypted, "secret.pdf")

    def test_rejects_wrong_magic(self) -> None:
        with self.assertRaisesRegex(DocumentError, "not a PDF"):
            extract_document(b"not actually pdf", "fake.pdf")


if __name__ == "__main__":
    unittest.main()
