# Remote document fetch and paging

`fetch_url` now shares `documents.extract_document` and `page_text` with workspace reads. It detects PDF/Office/EPUB/ODF downloads from media type, Content-Disposition filename, or final URL, reads them under the existing 5 MiB wire cap, and provides `start_character`/`max_characters` windows for both documents and long web text. Keep binary refusal as the fallback for unknown downloads. Tests use a local HTTP DOCX attachment and verify follow-up paging.
