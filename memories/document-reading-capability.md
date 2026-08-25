# Treat documents as a first-class bounded tool

Binary documents are common probe inputs but `read_file` cannot decode them. The `read_document` tool now extracts PDF, OOXML, OpenDocument, EPUB, and HTML text, preserves useful page/sheet structure, and pages long output by character offset. Keep extraction bounded at input, archive expansion, PDF page/decompression, and retained-text layers; use workspace-contained byte reads rather than opening resolved paths. Cache only the latest extraction by path plus content digest so follow-up pages are cheap and rewrites invalidate safely.
