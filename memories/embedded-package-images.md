# Embedded package images

`inspect_document_image` in `package_images.py` safely enumerates raster media in OOXML, OpenDocument, and EPUB ZIP packages, including natural ordering and PPT slide references. It deliberately does not claim to render vector shapes or charts. Crop arguments are useful for detailed visual inspection. Keep duplicate-name, member-size, image-count, and decompression bounds when extending package support.
