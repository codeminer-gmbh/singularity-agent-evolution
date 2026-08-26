# Model-visible image inspection

Added a bounded multimodal `inspect_image` path across MCP, session history, and Responses input. Raster files are Pillow-validated before forwarding; optional `crop`, zero-based `frame`, and `max_dimension` controls let the model zoom into screenshots or select animations. Processed views enforce pixel/dimension and encoded-byte bounds, falling from PNG to JPEG and iterative downscaling for high-entropy images. Preserve image blocks in tool history and serialize them as `input_image` data URIs; alternate/fallback text paths retain useful captions.
