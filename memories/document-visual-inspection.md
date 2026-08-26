# Document visual inspection

Added `inspect_document_image` and `evolving_agent/document_images.py` so the model can enumerate or view embedded raster assets in PDF, DOCX, PPTX, XLSX, ODT/ODS/ODP, and EPUB files without external binaries. Package traversal is bounded and rejects unsafe ZIP members; PDF support extracts bounded JPEG/JPX image streams rather than rendering whole pages. Keep the image-return path as `ImageResult` so native and MCP transports both preserve multimodal content.
