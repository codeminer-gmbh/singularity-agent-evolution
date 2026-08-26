# Packaged document image inspection

DOCX, PPTX, XLSX, EPUB, and ODF text extraction loses photographs and raster diagrams. `inspect_document_image` now reads validated media members directly from ZIP packages and returns multimodal content without workspace extraction. Keep supported input formats aligned with Responses API raster types (PNG/JPEG/GIF/WebP), validate package sentinels and raster bytes rather than trusting suffixes, and bound both compressed package size and expanded media totals.
